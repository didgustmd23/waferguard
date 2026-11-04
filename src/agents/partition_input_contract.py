"""확정 분할과 커밋된 구간 내보내기 기록에 묶인 입력 계약. 임의 CSV를 Train으로 인정하지 않는다."""

from dataclasses import asdict, dataclass
import json

from src.preprocessing.contracts import ColumnRoles
from src.preprocessing.split import _digest
from .input_snapshot import SNAPSHOT_VERSION, Snapshot, verify_snapshot
from .split_evidence import CommittedArtifact, ConfirmedSplit, read_metadata
from .artifacts import _root


# ==========================================
# 내보내기 형식과 Test 결합
# - 형식은 승인 scope의 정책 버전으로만 정한다. 영수증의 자기 선언으로 정하지 않는다.
# - 새 정책(v3 CSV·v4 typed)은 Test 폴더·기록이 반드시 있어야 한다. 그 밖의 이전 형식은 기존 고정 목록(Test 없음)만 받는다.
# - Test는 후보·적용 입력 계약으로 열지 않는다. bind_test_partition은 전달용 읽기 결합이다.
# ==========================================

RECEIPTS = {"partition_export_v1": "partition_exports_v1", "partition_export_v3": "partition_exports_v3",
            "partition_export_v2": "partition_exports_v2", "partition_export_v4": "partition_exports_v4"}
TEST_POLICIES = ("partition_export_v3", "partition_export_v4")
NO_TEST_MESSAGE = "이 작업의 내보내기에는 Test가 없습니다(이전 형식). 새 작업으로 다시 진행하세요."


def export_partitions(export):
    """승인 범위의 내보내기 정책으로 완료 폴더의 구간 목록을 정한다."""
    return ("train", "validation", "test") if export.scope.policy_version in TEST_POLICIES else ("train", "validation")


def bind_typed_partition_input(split, export, partition, roles):
    """v2 typed 내보내기(이전 v2·새 v4)만 자료형 보존 구간 계약으로 복원한다. 임의 파일·Test는 받지 않는다."""
    from src.preprocessing.tabular_bundle import BundleRef
    from .tabular_source_contract import TabularPartitionInputContract
    # 분할·내보내기 증거 재검사는 아래 contract.check()가 수행한다. 영수증은 크기 제한 JSON으로만 먼저 읽는다.
    receipt = read_metadata(export.directory / "partition_exports.json")
    policy = export.scope.policy_version
    if (partition not in ("train", "validation") or policy not in ("partition_export_v2", "partition_export_v4")
            or receipt.get("schema_version") != RECEIPTS[policy] or split.artifact.scope.policy_version != "tabular_split_v2"
            or receipt.get("roles") != json.loads(json.dumps(asdict(roles)))):
        raise ValueError("승인된 v2 분할·내보내기·역할이 필요합니다.")
    try:
        contract = TabularPartitionInputContract(split, export, partition, BundleRef.from_dict(receipt["partitions"][partition]["bundle"]),
                                                 json.dumps(asdict(roles), ensure_ascii=False), receipt["source_id"])
    except (KeyError, TypeError) as error:
        raise ValueError("내보내기 영수증의 구간 기록이 올바르지 않습니다.") from error
    contract.check()
    return contract


@dataclass(frozen=True)
class PartitionInputContract:
    """로컬 전용 구간 계약. 데이터·라벨·대치 통계를 포함하지 않고 변환도 실행하지 않는다."""

    split: ConfirmedSplit
    export: CommittedArtifact
    partition: str
    snapshot: Snapshot
    roles_json: str
    schema_version: str = "partition_input_v1"

    def __post_init__(self):
        if not isinstance(self.split, ConfirmedSplit) or not isinstance(self.export, CommittedArtifact):
            raise TypeError("확정 분할과 커밋 내보내기 증거가 필요합니다.")

        if self.partition not in ("train", "validation") or self.schema_version != "partition_input_v1":
            raise ValueError("초기 입력 계약은 Train·Validation만 지원합니다.")

        if not isinstance(self.snapshot, Snapshot):
            raise TypeError("구간의 Snapshot 계약이 필요합니다.")

        self.roles

    @property
    def roles(self):
        value = json.loads(self.roles_json)

        if type(value) is not dict or set(value) != set(ColumnRoles.__dataclass_fields__):
            raise ValueError("구간 입력의 컬럼 역할 계약이 올바르지 않습니다.")

        for name in ("numeric", "categorical", "identifiers"):
            if type(value[name]) is not list:
                raise ValueError("구간 컬럼 역할 목록은 JSON 배열이어야 합니다.")

            value[name] = tuple(value[name])

        return ColumnRoles(**value)

    @property
    def snapshot_directory(self):
        # 입력 JSON에서 임의 경로를 받지 않고 검증된 산출물 아래의 고정 구간명만 사용한다.
        return self.export.directory / self.partition

    @property
    def row_positions(self):
        return self.split.positions(self.partition)

    @property
    def contract_id(self):
        return _digest(asdict(self))

    def check(self):
        """저장된 객체의 선언만 믿지 않고 승인·커밋·구간·바이트 결합을 다시 확인한다."""
        actual = bind_partition_input(self.split, self.export, self.partition, self.roles)

        if actual != self:
            raise ValueError("구간 입력 계약이 현재 증거와 다릅니다.")

        return True


def bind_partition_input(split, export, partition, roles):
    """이미 내보낸 결과만 결합한다. CSV 추출·새 snapshot 생성·분할·fit은 수행하지 않는다."""
    if not isinstance(split, ConfirmedSplit) or not isinstance(export, CommittedArtifact) or not isinstance(roles, ColumnRoles):
        raise TypeError("확정 분할·내보내기 증거·ColumnRoles가 필요합니다.")

    if partition not in ("train", "validation"):
        raise ValueError("Test는 초기 변환 입력 계약에 자동 포함하지 않습니다.")

    split.check()
    export.check()

    if export.scope.tool_id != "run_ingest" or export.scope.source_id != split.artifact.scope.source_id:
        raise ValueError("동일 원본의 승인된 구간 내보내기 작업이 필요합니다.")

    root = _root(export.directory)
    # 새 정책은 Test 폴더가 반드시 있어야 하고, 이전 정책 완료 결과는 기존 목록(Test 없음)만 받는다.
    names = export_partitions(export)
    receipt_version = "partition_exports_v3" if export.scope.policy_version in TEST_POLICIES else "partition_exports_v1"

    if {path.name for path in root.iterdir()} != {"partition_exports.json", "AGENT_COMPLETE.json", *names}:
        raise ValueError("내보내기 파일 계약이 올바르지 않습니다.")

    receipt = read_metadata(root / "partition_exports.json")
    expected_roles = json.loads(json.dumps(asdict(roles)))
    required = {"schema_version", "split_evidence_id", "source_id", "proposal_id", "roles", "partitions"}

    if set(receipt) != required or receipt["schema_version"] != receipt_version:
        raise ValueError("검증된 구간 내보내기 기록이 필요합니다.")

    if (
        receipt["split_evidence_id"] != split.signature
        or receipt["source_id"] != split.artifact.scope.source_id
        or receipt["proposal_id"] != split.proposal["proposal_id"]
        or receipt["roles"] != expected_roles
    ):
        raise ValueError("내보내기 출처·분할·컬럼 역할이 기대 계약과 다릅니다.")

    partitions = receipt["partitions"]

    if type(partitions) is not dict or set(partitions) != set(names):
        raise ValueError("승인된 내보내기 구간 목록이 필요합니다.")

    snapshots = {}

    for name in names:
        record = partitions[name]
        positions = split.positions(name)

        if type(record) is not dict or set(record) != {"row_count", "row_positions_sha256", "snapshot"}:
            raise ValueError("구간별 내보내기 필드가 올바르지 않습니다.")

        if type(record["row_count"]) is not int or record["row_count"] != len(positions) or record["row_positions_sha256"] != _digest(list(positions)):
            raise ValueError("구간의 행 수·순서 식별값이 확정 분할과 다릅니다.")

        if type(record["snapshot"]) is not dict or set(record["snapshot"]) != set(Snapshot.__dataclass_fields__):
            raise ValueError("구간 복사본의 크기·해시 계약이 올바르지 않습니다.")

        snapshots[name] = Snapshot(**record["snapshot"])

    selected = snapshots[partition]
    marker = read_metadata(root / partition / "snapshot.json")

    if marker != {"version": SNAPSHOT_VERSION, **asdict(selected)} or not verify_snapshot(root / partition, selected):
        raise ValueError("선택한 구간의 실제 복사본이 내보내기 기록과 다릅니다.")

    # 전체 원본·Test CSV를 파싱하지 않는다. 승인된 내보내기의 파생 관계를 신뢰 경계로 둔다.
    export.check()

    return PartitionInputContract(
        split, export, partition, selected,
        json.dumps(expected_roles, ensure_ascii=False, sort_keys=True, allow_nan=False),
    )


def _bind_csv_test(split, export, roles):
    """v3 CSV Test 구간을 영수증·snapshot 해시에 결합하고 헤더를 읽는다. 후보 입력 계약을 만들지 않는다."""
    import csv
    from .partition_csv import iter_csv_rows
    from .worker_paths import _path

    # Train 결합이 같은 영수증·파일 목록·세 구간 기록 형식을 검사한다(Test 기록 형식 포함).
    bind_partition_input(split, export, "train", roles)
    root = _root(export.directory)
    record = read_metadata(root / "partition_exports.json")["partitions"]["test"]
    snapshot = Snapshot(**record["snapshot"])

    if read_metadata(root / "test/snapshot.json") != {"version": SNAPSHOT_VERSION, **asdict(snapshot)} or not verify_snapshot(root / "test", snapshot):
        raise ValueError("Test 구간 복사본이 내보내기 기록과 다릅니다.")

    old_limit = csv.field_size_limit(1024 * 1024)

    try:
        with _path(root / "test/input.bin", directory=False).open(encoding="utf-8", newline="") as stream:
            header = next(iter_csv_rows(stream), None)
    finally:
        csv.field_size_limit(old_limit)

    if not header or not verify_snapshot(root / "test", snapshot):
        raise ValueError("Test 구간 헤더를 확인하지 못했습니다.")

    return {"snapshot": snapshot, "columns": header, "source_id": split.artifact.scope.source_id}


def _bind_typed_test(split, export, roles):
    """v4 typed Test 구간을 영수증·묶음 지문·행 위치·계보에 결합한다. 후보 입력 계약을 만들지 않는다."""
    from src.preprocessing.tabular_bundle import BundleRef, read_bundle_schema
    from .tabular_source_contract import check_typed_partition

    # Train 결합이 승인·커밋·영수증·파일 목록(Test 포함)을 검사한다.
    train = bind_typed_partition_input(split, export, "train", roles)
    receipt = read_metadata(export.directory / "partition_exports.json")

    try:
        bundle = BundleRef.from_dict(receipt["partitions"]["test"]["bundle"])
    except (KeyError, TypeError) as error:
        raise ValueError("내보내기 영수증의 Test 기록이 올바르지 않습니다.") from error

    check_typed_partition(split, export, "test", bundle, train.parent_source_id, roles, split.positions("test"))
    columns = [column["name"] for column in read_bundle_schema(export.directory / "test", expected=bundle)["columns"]]
    return {"bundle": bundle, "columns": columns, "source_id": train.parent_source_id}


def bind_test_partition(split, export, roles, *, against_source=False):
    """확정 Test 구간을 전달용으로 읽기 결합한다. 후보·적용 입력이 아니며 데이터를 반환하지 않는다.

    against_source면 커밋된 내보내기 실행의 선택 기록으로 승인 범위(config)와 같은 계약을 다시 만들고, 부모가 승인 출처를
    다시 읽어 Test 행 값을 대조한다. 이전 형식(Test 없음)은 원인과 다음 행동을 담은 ValueError로 거부한다.
    """
    if not isinstance(split, ConfirmedSplit) or not isinstance(export, CommittedArtifact) or not isinstance(roles, ColumnRoles):
        raise TypeError("확정 분할·내보내기 증거·ColumnRoles가 필요합니다.")

    policy = export.scope.policy_version

    if policy not in TEST_POLICIES:
        raise ValueError(NO_TEST_MESSAGE)

    bound = _bind_typed_test(split, export, roles) if policy == "partition_export_v4" else _bind_csv_test(split, export, roles)

    if against_source:
        from .partition_export_results import read_partition_export

        if read_partition_export(export.directory, committed_export_contract(split, export), committed=True, against_source=True) is None:
            raise ValueError("Test 구간이 승인된 출처의 확정 Test 행과 다릅니다.")

    positions = split.positions("test")
    return dict(bound, partition="test", directory=export.directory / "test", positions=positions,
                kind="typed" if policy == "partition_export_v4" else "csv")


def committed_export_contract(split, export):
    """커밋된 내보내기 실행의 선택 기록으로 계약을 다시 만든다. 승인 scope의 config와 같아야만 쓴다(현재 코드 지문과 무관)."""
    from src.preprocessing.split import _digest as digest
    from .eda_input_contract import EdaInputContract
    from .partition_export_contract import PartitionExportContract, TabularExportContract
    from .tabular_source_contract import TabularEdaInputContract

    record = read_metadata(_root(export.run_directory) / "selection.json")

    if set(record) != {"split_run", "split_scope", "split_evidence_id", "source", "max_partition_bytes", "code_id", "plan_id"}:
        raise ValueError("내보내기 선택 기록의 필드가 올바르지 않습니다.")

    if record["split_evidence_id"] != split.signature:
        raise ValueError("내보내기 선택 기록의 확정 분할이 다릅니다.")

    if export.scope.policy_version == "partition_export_v4":
        contract = TabularExportContract(split, TabularEdaInputContract.from_dict(record["source"]), record["max_partition_bytes"])
    else:
        contract = PartitionExportContract(split, EdaInputContract.from_json(json.dumps(record["source"])), record["max_partition_bytes"])

    # 선택 기록만 바꿔 다른 출처를 끼우지 못하게, 승인된 실행 인자(config)와 같은 계약인지 확인한다.
    if digest(contract.packet(record["code_id"])) != export.scope.config_id:
        raise ValueError("내보내기 선택 기록이 승인된 실행 범위와 다릅니다.")

    return contract
