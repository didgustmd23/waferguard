"""전달 묶음의 생성·독립 검사·변조·상한을 합성 입력으로 검증한다."""

from contextlib import redirect_stdout
import io
import json
import shutil
from pathlib import Path
import unittest
from unittest.mock import patch

from tests.agents import test_preparation_pipeline as fixtures
from src.agents import csv_handoff_cli as cli
from src.agents import preparation_pipeline_cli as pipeline
from src.agents.csv_handoff_contract import verify_bundle, PAYLOAD_FILES
from src.agents.preparation_apply_worker import execute_request as apply_worker
from src.agents.artifacts import _fingerprint
from src.preprocessing.transform import TabularPreprocessor


class CsvHandoffTest(unittest.TestCase):
    fixture_commit = fixtures.PreparationPipelineTest.fixture_commit
    complete = fixtures.PreparationPipelineTest.complete
    transport = fixtures.PreparationPipelineTest.transport
    create_run = fixtures.PreparationPipelineTest.create_run
    finish_candidate = fixtures.PreparationPipelineTest.finish_candidate
    approve = fixtures.PreparationPipelineTest.approve
    review = fixtures.PreparationPipelineTest.review

    def setUp(self):
        # 합성 승인 안내만 숨긴다. unittest 실패·결과는 그대로 출력한다.
        redirect = redirect_stdout(io.StringIO())
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)
        fixtures.PreparationPipelineTest.setUp(self)
        self.create_run()
        self.finish_candidate()
        self.review()
        pipeline.operate("example", "next")
        pipeline.operate("example", "next")
        approval = self.approve("APPLY")

        with patch("src.agents.preparation_apply.run_apply_worker", side_effect=lambda request, root, signal: self.transport(request, root, signal, apply_worker)):
            self.assertEqual(pipeline.operate("example", "next", approval["approval_id"])["status"], "completed")

        self.handoffs = self.root / "handoffs"
        self.handoffs.mkdir()
        context = patch("src.agents.csv_handoff_cli._directory", side_effect=lambda name, **kwargs: self.handoffs / name)
        context.start()
        self.addCleanup(context.stop)

    def make_bundle(self, name="example", maximum=1024 * 1024):
        return cli.export_bundle("example", name, maximum, confirmed=True)

    def rewrite_manifest(self, root):
        """해시 정합성이 있어도 내용 계약 위반을 차단하는지 확인하는 합성 보정."""
        path = root / "HANDOFF_COMPLETE.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        # 묶음이 선언한 파일 목록 그대로 다시 계산한다(형식별 고정 목록이 다르므로 목록을 바꾸지 않는다).
        manifest["files"] = {name: _fingerprint(root / name) for name in manifest["files"]}
        manifest["payload_bytes"] = sum(record["size"] for record in manifest["files"].values())
        path.write_text(json.dumps(manifest), encoding="utf-8")

    def test_roundtrip_without_refit_or_original_logs(self):
        """재변환 없이 복사하고 독립 검사는 원래 로그를 읽지 않는다."""
        before = {str(path): _fingerprint(path) for path in self.apply_root.rglob("*.csv")}

        with patch.object(TabularPreprocessor, "fit", side_effect=AssertionError("재산출")), patch.object(TabularPreprocessor, "transform", side_effect=AssertionError("재변환")):
            self.assertEqual(self.make_bundle()["status"], "handoff_created")

        with patch("src.agents.preparation_pipeline_cli.open_run", side_effect=AssertionError("출처 로그 접근")):
            self.assertEqual(verify_bundle(self.handoffs / "example")["status"], "handoff_verified")

        for path, expected in before.items():
            self.assertEqual(_fingerprint(Path(path)), expected)

        with self.assertRaises(FileExistsError):
            self.make_bundle()

    def test_modified_extra_and_missing_files(self):
        """수정·추가·누락된 파일은 모두 거부한다."""
        self.make_bundle()

        for mode in ("modified", "extra", "missing"):
            root = self.handoffs / mode
            shutil.copytree(self.handoffs / "example", root)

            if mode == "modified":
                (root / "prepared/train_features.csv").write_text("changed", encoding="utf-8")
            elif mode == "extra":
                (root / "unexpected.txt").write_text("extra", encoding="utf-8")
            else:
                (root / "preprocessor.json").unlink()

            with self.subTest(mode=mode), self.assertRaises((ValueError, OSError)):
                verify_bundle(root)

    def test_structure_rejected_after_hash_update(self):
        """해시를 갱신해도 잘못된 특징·수치·원본 매핑·출처는 거부한다."""
        self.make_bundle()

        for mode in ("columns", "nan", "mapping", "positions", "provenance"):
            root = self.handoffs / mode
            shutil.copytree(self.handoffs / "example", root)

            if mode in ("columns", "nan"):
                path = root / "prepared/train_features.csv"
                lines = path.read_text(encoding="utf-8").splitlines()

                if mode == "columns":
                    lines[0] = "wrong" + lines[0]
                else:
                    fields = lines[1].split(",")
                    fields[0] = "nan"
                    lines[1] = ",".join(fields)

                path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                report_path = root / "prepared/application.json"
                report = json.loads(report_path.read_text(encoding="utf-8"))
                fingerprint = _fingerprint(path)
                report["partitions"]["train"]["features"] = {"size_bytes": fingerprint["size"], "sha256": fingerprint["sha256"]}
                report_path.write_text(json.dumps(report), encoding="utf-8")
            elif mode == "positions":
                path = root / "prepared/train_rows.json"
                value = json.loads(path.read_text(encoding="utf-8"))
                value["row_positions"][1] = value["row_positions"][0]
                path.write_text(json.dumps(value), encoding="utf-8")
                report_path = root / "prepared/application.json"
                report = json.loads(report_path.read_text(encoding="utf-8"))
                fingerprint = _fingerprint(path)
                report["partitions"]["train"]["row_contract"] = {"size_bytes": fingerprint["size"], "sha256": fingerprint["sha256"]}
                report_path.write_text(json.dumps(report), encoding="utf-8")
            elif mode == "mapping":
                path = root / "feature_mapping.json"
                value = json.loads(path.read_text(encoding="utf-8"))
                value["features"][0]["source_column"] = "wrong"
                path.write_text(json.dumps(value), encoding="utf-8")
            else:
                path = root / "provenance.json"
                value = json.loads(path.read_text(encoding="utf-8"))
                value["preprocessor_sha256"] = "0" * 64
                path.write_text(json.dumps(value), encoding="utf-8")

            self.rewrite_manifest(root)

            with self.subTest(mode=mode), self.assertRaises(ValueError):
                verify_bundle(root)

    def test_limits_confirmation_and_cancelled_source(self):
        """명시 선택·합계 상한·취소 상태를 확인하고 부분 결과를 확정하지 않는다."""
        with self.assertRaises(ValueError):
            cli.export_bundle("example", "unconfirmed", 1024 * 1024)

        with self.assertRaises(ValueError):
            self.make_bundle("too_small", 1)

        self.assertFalse((self.handoffs / "too_small").exists())
        self.assertTrue(list(self.handoffs.glob("too_small.partial-*")))
        (self.pipeline_root / "CANCEL_REQUESTED").touch()

        with self.assertRaises(ValueError):
            self.make_bundle("cancelled")

        self.assertFalse((self.handoffs / "cancelled").exists())

    def test_unfinished_source_rejected(self):
        """후보 검토만 있는 상태를 전달 완료로 취급하지 않는다."""
        from src.agents import preparation_apply_cli as application

        tool = application.open_run("example-apply")
        state = tool.states.load()
        state.status = "running"
        tool.states.save(state, expected_revision=state.revision)

        with self.assertRaises(ValueError):
            self.make_bundle("unfinished")

        self.assertFalse((self.handoffs / "unfinished").exists())

    def test_bundle_includes_verbatim_test_rows_and_reader(self):
        """확정 Test 행을 변환 없이 test/에 넣고 Train·Validation 특징과 구분한다. reader는 원래 문자열을 그대로 돌려준다."""
        from src.agents.csv_handoff_contract import load_handoff_test
        before = {str(path): _fingerprint(path) for path in self.export.directory.rglob("*") if path.is_file()}
        self.make_bundle()
        bundle = self.handoffs / "example"
        positions = list(self.split.positions("test"))
        self.assertEqual({path.name for path in (bundle / "test").iterdir()}, {"test.csv", "test_rows.json"})
        self.assertEqual((bundle / "test/test.csv").read_bytes(), (self.export.directory / "test/input.bin").read_bytes())
        rows = json.loads((bundle / "test/test_rows.json").read_text(encoding="utf-8"))
        self.assertEqual({key: rows[key] for key in ("schema_version", "partition", "row_count", "row_positions", "columns",
                                                     "transformed", "fit_used", "split_evidence_id", "source_id")},
                         {"schema_version": "test_partition_rows_v1", "partition": "test", "row_count": len(positions),
                          "row_positions": positions, "columns": ["x", "id", "text", "label"], "transformed": False,
                          "fit_used": False, "split_evidence_id": self.split.signature,
                          "source_id": self.split.artifact.scope.source_id})
        self.assertEqual(verify_bundle(bundle)["schema_version"], "csv_preparation_handoff_v3")
        frame, loaded = load_handoff_test(bundle)
        self.assertEqual(loaded, positions)
        self.assertEqual(list(frame.columns), ["x", "id", "text", "label"])
        # 앞자리 0·소수 문자열·한글·인용·줄바꿈이 원래 문자열 그대로다(자료형 재추론 없음).
        self.assertEqual(frame.values.tolist(), [self.rows[position] for position in positions])
        provenance = json.loads((bundle / "provenance.json").read_text(encoding="utf-8"))
        self.assertEqual({key: provenance[key] for key in ("test_exported", "test_fit_used", "test_transformed", "test_rows")},
                         {"test_exported": True, "test_fit_used": False, "test_transformed": False, "test_rows": len(positions)})
        self.assertNotIn("test_used", provenance)
        train = json.loads((bundle / "prepared/train_rows.json").read_text(encoding="utf-8"))["row_positions"]
        validation = json.loads((bundle / "prepared/validation_rows.json").read_text(encoding="utf-8"))["row_positions"]
        self.assertFalse(set(positions) & (set(train) | set(validation)))
        self.assertEqual(len(positions) + len(train) + len(validation), len(self.rows))
        readme = (bundle / "README.md").read_text(encoding="utf-8")
        self.assertIn("test/test.csv", readme)
        self.assertIn("load_handoff_test", readme)
        self.assertEqual({str(path): _fingerprint(path) for path in self.export.directory.rglob("*") if path.is_file()}, before)

    def test_test_file_changed_after_value_check_is_rejected(self):
        """값 대조(bind) 뒤 복사 동안만 내보내기 Test 파일이 바뀌고 다시 복원되면, 행 수가 같아도 대조한 지문과 달라 묶음을 만들지 않는다.

        복원 뒤에는 내보내기 커밋 재검사가 통과하므로, 복사본 자체를 bind에서 검증한 지문과 대조해야만 막힌다.
        """
        import os
        bind, copy = cli.bind_test_partition, cli._copy_checked
        path = self.export.directory / "test/input.bin"
        saved = path.read_bytes()

        def tamper(*args, **kwargs):
            bound = bind(*args, **kwargs)
            raw = bytearray(saved)
            # 헤더 뒤 첫 숫자 하나만 바꿔 행 수·헤더는 그대로 둔다.
            index = next(i for i in range(raw.index(b"\n") + 1, len(raw)) if chr(raw[i]).isdigit())
            raw[index] = ord(str((int(chr(raw[index])) + 1) % 10))
            os.chmod(path, 0o666)
            path.write_bytes(bytes(raw))
            return bound

        def restore(source, destination, budget):
            size = copy(source, destination, budget)
            if Path(destination).name == "test.csv":
                path.write_bytes(saved)
            return size

        with patch("src.agents.csv_handoff_cli.bind_test_partition", side_effect=tamper), \
                patch("src.agents.csv_handoff_cli._copy_checked", side_effect=restore), self.assertRaises(ValueError):
            self.make_bundle("changed")

        self.assertFalse((self.handoffs / "changed").exists())

    def test_oversized_test_rows_record_is_rejected_before_folder(self):
        """test_rows.json이 읽기 상한(8 MiB)을 넘으면 폴더를 만들기 전에 고정 문구로 거부하고 .partial을 남기지 않는다."""
        original = cli.bind_test_partition

        def oversized(*args, **kwargs):
            bound = original(*args, **kwargs)
            return {**bound, "columns": bound["columns"] + ["c" * (9 * 1024 * 1024)]}

        with patch("src.agents.csv_handoff_cli.bind_test_partition", side_effect=oversized), \
                self.assertRaisesRegex(ValueError, "Test 행 위치 기록"):
            self.make_bundle("oversized", 64 * 1024 * 1024)

        self.assertFalse((self.handoffs / "oversized").exists())
        self.assertFalse(list(self.handoffs.glob("oversized.partial-*")))

    def legacy_copy(self, name):
        """새 묶음을 이전 v1 형식(Test 없음·이전 provenance·이전 안내서)으로 되돌린 합성 legacy 묶음."""
        root = self.handoffs / name
        shutil.copytree(self.handoffs / "example", root)
        shutil.rmtree(root / "test")
        path = root / "provenance.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        for key in ("test_exported", "test_fit_used", "test_transformed", "test_rows", "test_positions_sha256"):
            value.pop(key)
        value.update(schema_version="csv_handoff_provenance_v1", test_used=False)
        path.write_text(json.dumps(value), encoding="utf-8")
        with (root / "README.md").open("w", encoding="utf-8", newline="") as stream:
            stream.write(cli.HANDOFF_README)
        manifest = json.loads((root / "HANDOFF_COMPLETE.json").read_text(encoding="utf-8"))
        manifest["schema_version"] = "csv_preparation_handoff_v1"
        manifest["files"] = {key: _fingerprint(root / key) for key in manifest["files"] if not key.startswith("test/")}
        manifest["payload_bytes"] = sum(item["size"] for item in manifest["files"].values())
        (root / "HANDOFF_COMPLETE.json").write_text(json.dumps(manifest), encoding="utf-8")
        return root

    def test_legacy_bundle_still_verifies_but_cannot_be_read_as_test(self):
        """이전 형식 완료 묶음은 그대로 검사하고, Test reader는 원인을 알리고 거부한다."""
        from src.agents.csv_handoff_contract import load_handoff_test
        self.make_bundle()
        legacy = self.legacy_copy("legacy")
        result = verify_bundle(legacy)
        self.assertEqual((result["schema_version"], result["test_exported"]), ("csv_preparation_handoff_v1", False))
        with self.assertRaises(ValueError):
            load_handoff_test(legacy)
        # 이전 형식에 Test 폴더를 붙이면 그 형식의 고정 파일 목록 위반이다.
        shutil.copytree(self.handoffs / "example/test", legacy / "test")
        with self.assertRaises(ValueError):
            verify_bundle(legacy)

    def test_test_files_are_bound_to_bundle_structure(self):
        """Test 파일 누락·추가·Train 위치와 겹치는 위치·헤더 변경은 해시를 다시 맞춰도 거부한다."""
        self.make_bundle()
        train = json.loads((self.handoffs / "example/prepared/train_rows.json").read_text(encoding="utf-8"))["row_positions"]

        for mode in ("missing", "extra", "overlap", "header"):
            root = self.handoffs / ("test_" + mode)
            shutil.copytree(self.handoffs / "example", root)

            if mode == "missing":
                (root / "test/test.csv").unlink()
            elif mode == "extra":
                (root / "test/extra.csv").write_text("x\n", encoding="utf-8")
            elif mode == "overlap":
                path = root / "test/test_rows.json"
                value = json.loads(path.read_text(encoding="utf-8"))
                value["row_positions"] = sorted(set(value["row_positions"][1:]) | {train[0]})
                path.write_text(json.dumps(value), encoding="utf-8")
                self.rewrite_manifest(root)
            else:
                path = root / "test/test.csv"
                path.write_bytes(path.read_bytes().replace(b"x,id", b"y,id", 1))
                rows_path = root / "test/test_rows.json"
                value = json.loads(rows_path.read_text(encoding="utf-8"))
                value["file"] = _fingerprint(path)
                rows_path.write_text(json.dumps(value), encoding="utf-8")
                self.rewrite_manifest(root)

            with self.subTest(mode=mode), self.assertRaises((ValueError, OSError)):
                verify_bundle(root)

    def test_new_bundle_requires_verified_test_export(self):
        """Test가 없는 이전 내보내기·커밋 뒤 바뀐 Test 내보내기로는 새 묶음을 만들지 않는다. 부분 결과도 남기지 않는다."""
        message = "이 작업의 내보내기에는 Test가 없습니다. 새 작업으로 다시 진행하세요."
        with patch("src.agents.csv_handoff_cli.bind_test_partition", side_effect=ValueError(message)):
            with self.assertRaises(ValueError) as caught:
                self.make_bundle("legacy_export")
        self.assertIn("Test가 없습니다", str(caught.exception))
        self.assertFalse((self.handoffs / "legacy_export").exists())
        self.assertFalse(list(self.handoffs.glob("legacy_export.partial-*")))

        path = self.export.directory / "test/input.bin"
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        path.write_bytes(original.replace(b"0.00", b"9.99", 1))
        with self.assertRaises(ValueError):
            self.make_bundle("changed_export")
        self.assertFalse((self.handoffs / "changed_export").exists())
        self.assertFalse(list(self.handoffs.glob("changed_export.partial-*")))


if __name__ == "__main__":
    unittest.main()
