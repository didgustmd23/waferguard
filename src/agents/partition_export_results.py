"""구간 내보내기의 부모 파일 검증.

Train·Validation은 파일·계약 구조와 해시를 검사한다. Test는 against_source=True일 때 부모가 승인된 출처(CSV snapshot 또는
typed 출처 묶음)를 다시 읽어 확정 Test 위치 행과 값·순서까지 대조한다. worker 산출물과 자체 영수증을 함께 고친 위조도 거부한다.
"""

from dataclasses import asdict
import csv
from itertools import zip_longest
import json
from pathlib import Path

from src.preprocessing.split import _digest
from .artifacts import _root
from .input_snapshot import SNAPSHOT_VERSION, Snapshot, verify_snapshot
from .partition_export_contract import PartitionExportContract
from .partition_csv import iter_csv_rows
from .split_evidence import read_metadata
from .worker_paths import _path


NAMES = ("train", "validation", "test")


def read_partition_export(directory, contract, *, committed=False, against_source=False):
    """예상 구간·출처·배정·역할·바이트·CSV 구조를 확인한다. against_source면 Test 값을 승인 출처와 대조한다."""
    from .partition_export_contract import TabularExportContract
    if type(contract) is TabularExportContract:
        return read_tabular_export(directory, contract, committed=committed, against_source=against_source)
    if not isinstance(contract, PartitionExportContract):
        raise TypeError("검증할 PartitionExportContract가 필요합니다.")

    old_field_limit = csv.field_size_limit(1024 * 1024)

    try:
        contract.check()
        root = _root(directory)
        expected_files = {"partition_exports.json", *NAMES}

        if committed:
            expected_files.add("AGENT_COMPLETE.json")

        if {path.name for path in root.iterdir()} != expected_files:
            return None

        receipt = read_metadata(root / "partition_exports.json")
        required = {"schema_version", "split_evidence_id", "source_id", "proposal_id", "roles", "partitions"}
        roles = contract.source.profile.roles

        if set(receipt) != required or receipt["schema_version"] != "partition_exports_v3":
            return None

        if (
            receipt["split_evidence_id"] != contract.split.signature
            or receipt["source_id"] != contract.split.artifact.scope.source_id
            or receipt["proposal_id"] != contract.split.proposal["proposal_id"]
            or receipt["roles"] != json.loads(json.dumps(asdict(roles)))
            or type(receipt["partitions"]) is not dict or set(receipt["partitions"]) != set(NAMES)
        ):
            return None

        expected_header = None

        for name in NAMES:
            record = receipt["partitions"][name]
            positions = contract.split.positions(name)

            if type(record) is not dict or set(record) != {"row_count", "row_positions_sha256", "snapshot"}:
                return None

            if type(record["row_count"]) is not int or record["row_count"] != len(positions) or record["row_positions_sha256"] != _digest(list(positions)):
                return None

            if type(record["snapshot"]) is not dict or set(record["snapshot"]) != set(Snapshot.__dataclass_fields__):
                return None

            snapshot = Snapshot(**record["snapshot"])

            if snapshot.max_input_bytes != contract.max_partition_bytes:
                return None

            marker = read_metadata(root / name / "snapshot.json")

            if marker != {"version": SNAPSHOT_VERSION, **asdict(snapshot)} or not verify_snapshot(root / name, snapshot):
                return None

            source = _path(root / name / "input.bin", directory=False)

            with source.open(encoding="utf-8", newline="") as stream:
                reader = iter_csv_rows(stream)
                header = next(reader, [])

                if not header or any(not value for value in header) or len(header) != len(set(header)) or not set(roles.required_columns).issubset(header):
                    return None

                if expected_header is not None and header != expected_header:
                    return None

                expected_header = header
                count = 0

                for row in reader:
                    count += 1

                    if count > len(positions) or len(row) != len(header):
                        return None

                if count != len(positions):
                    return None

            # 구조 검사 중 변경된 파일도 완료로 인정하지 않는다.
            if not verify_snapshot(root / name, snapshot):
                return None

        if against_source and not _check_csv_test(root, contract, expected_header):
            return None

        contract.check()

        return receipt
    except (OSError, ValueError, TypeError, KeyError, UnicodeError, csv.Error, OverflowError, RecursionError):
        return None
    finally:
        csv.field_size_limit(old_field_limit)


def _check_csv_test(root, contract, header):
    """승인된 원본 snapshot을 다시 스트리밍해 Test CSV가 확정 Test 위치의 원본 행과 순서까지 같은지 대조한다."""
    source = contract.source
    directory = Path(source.snapshot_directory)

    if not verify_snapshot(directory, source.snapshot):
        return False

    wanted = iter(contract.split.positions("test"))
    target = next(wanted, None)

    with _path(directory / "input.bin", directory=False).open(encoding="utf-8-sig", newline="") as original, \
            _path(root / "test/input.bin", directory=False).open(encoding="utf-8", newline="") as exported:
        rows, written = iter_csv_rows(original), iter_csv_rows(exported)

        if next(rows, None) != header or next(written, None) != header:
            return False

        for index, row in enumerate(rows):
            if index == target:
                # 문자열 그대로 비교한다. 다른 행·위치를 바꾼 행은 같은 자리에서 달라진다.
                if next(written, None) != row:
                    return False

                target = next(wanted, None)

        if target is not None or next(written, None) is not None:
            return False

    # 대조 중 원본 복사본이 바뀌었으면 결과를 인정하지 않는다.
    return verify_snapshot(directory, source.snapshot)


def read_tabular_export(directory, contract, *, committed=False, against_source=False):
    """v2 구간의 스키마·내용 지문·원래 행 위치·생성 계보를 대조한다. against_source면 Test 값을 출처 묶음과 대조한다."""
    from src.preprocessing.tabular_bundle import BundleRef, inspect_bundle, read_bundle_schema, read_bundle_provenance, iter_bundle_rows
    try:
        contract.check()
        root = _root(directory)
        names = {"partition_exports.json", *NAMES} | ({"AGENT_COMPLETE.json"} if committed else set())
        if {p.name for p in root.iterdir()} != names:
            return None
        receipt = read_metadata(root / "partition_exports.json")
        source = contract.source.source
        if (set(receipt) != {"schema_version", "source_id", "split_evidence_id", "roles", "partitions"}
                or receipt["schema_version"] != "partition_exports_v4" or receipt["source_id"] != source.source_id
                or receipt["split_evidence_id"] != contract.split.signature
                or _digest(receipt["roles"]) != _digest(asdict(contract.source.profile.roles))
                or type(receipt["partitions"]) is not dict or set(receipt["partitions"]) != set(NAMES)):
            return None
        schema = read_bundle_schema(source.bundle_directory, expected=source.bundle)
        for name in NAMES:
            record = receipt["partitions"][name]
            positions = contract.split.positions(name)
            if type(record) is not dict or set(record) != {"bundle", "row_positions_sha256"}:
                return None
            reference = BundleRef.from_dict(record["bundle"])
            if reference.rows != len(positions) or reference.columns != source.bundle.columns or record["row_positions_sha256"] != _digest(list(positions)):
                return None
            inspect_bundle(root / name, expected=reference, max_bytes=contract.max_partition_bytes)
            actual_schema = read_bundle_schema(root / name, expected=reference)
            if actual_schema["columns"] != schema["columns"] or actual_schema["columns_name"] != schema["columns_name"]:
                return None
            if tuple(row[0] for row in iter_bundle_rows(root / name, expected=reference)) != positions:
                return None
            provenance = read_bundle_provenance(root / name, expected=reference)
            if provenance != {"parent_source_id": source.source_id, "split_signature": contract.split.signature,
                              "row_positions_sha256": record["row_positions_sha256"]}:
                return None
        if against_source and not _check_typed_test(root, contract, BundleRef.from_dict(receipt["partitions"]["test"]["bundle"])):
            return None
        contract.check()
        return receipt
    except (OSError, ValueError, TypeError, KeyError, UnicodeError, OverflowError, RecursionError):
        return None


def _check_typed_test(root, contract, reference):
    """승인된 출처 typed 묶음을 다시 읽어 Test 묶음의 위치·인덱스·값과 스키마가 출처의 Test 위치 행과 같은지 대조한다."""
    from src.preprocessing.tabular_bundle import _encode, iter_bundle_rows, read_bundle_schema

    source = contract.source.source
    source.check_input()
    expected, actual = (read_bundle_schema(source.bundle_directory, expected=source.bundle),
                        read_bundle_schema(root / "test", expected=reference))

    # 부분 묶음은 인덱스 종류(range→index)만 달라질 수 있다. 컬럼·컬럼 이름·인덱스 자료형·이름은 같아야 한다.
    if (actual["columns"] != expected["columns"] or actual["columns_name"] != expected["columns_name"]
            or [actual["index"].get(key) for key in ("dtype", "name")] != [expected["index"].get(key) for key in ("dtype", "name")]):
        return False

    wanted = set(contract.split.positions("test"))

    def encoded(rows):
        # 저장 형식 그대로 비교한다. NaN·결측·자료형 태그가 다르면 같은 값으로 보지 않는다.
        for position, index, values in rows:
            yield position, _encode(index), [_encode(value) for value in values]

    pairs = zip_longest(encoded(row for row in iter_bundle_rows(source.bundle_directory, expected=source.bundle) if row[0] in wanted),
                        encoded(iter_bundle_rows(root / "test", expected=reference)))

    if any(left is None or right is None or left != right for left, right in pairs):
        return False

    source.check_input()
    return True
