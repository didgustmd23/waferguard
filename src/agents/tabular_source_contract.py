"""v2 표형 출처·프로파일·구간을 기존 승인 소비와 커밋 증거에 결합한다.

표형 출처는 두 종류다. 입력 검사·생성으로 만든 원래 작업용 표(TabularSourceContract)와 시간 결측 복원을 적용한 파생 표
(TimeRestoredSource). 하위 단계(분할·내보내기)는 두 계약의 같은 인터페이스(source_id·packet·bundle·bundle_directory·limits·
check_input·origin·commit·run_directory·protected_directories·kind)만 쓴다.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re

from src.preprocessing.contracts import ColumnRoles
from src.preprocessing.profiles import profile_from_dict
from src.preprocessing.tabular_bundle import (
    BundleRef, inspect_bundle, iter_bundle_rows, read_bundle_schema, read_bundle_provenance, scoped_result,
)
from src.preprocessing.tabular_loaders import CsvReadSpec
from .artifacts import _root
from .input_snapshot import Snapshot, verify_snapshot
from .split_evidence import CommittedArtifact, ConfirmedSplit, read_metadata
from .strict_json import loads
from .worker_contract import WorkerLimits


POLICY_VERSION = "tabular_input_v2"
TIME_POLICY_VERSION = "tabular_time_restore_v1"
ADAPTER_ID = "tabular_canonical_v2"
MAX_CONTRACT_BYTES = 1024 * 1024
# 하위 단계가 받는 표형 출처 ID 형식(원래 생성 표·시간 복원 파생 표). worker는 같은 값을 tabular_worker_input에 둔다.
SOURCE_ID_PATTERN = r"tabular_(?:time_)?source:[0-9a-f]{64}"


def _require(condition):
    if not condition:
        raise ValueError("표형 출처·승인 또는 계보 계약이 일치하지 않습니다.")


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _digest(value):
    # 기존 split/evidence와 같은 JSON 직렬화 규칙으로 단계 간 해시를 대조한다.
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hash(value):
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None)


def _dict(value, cls):
    _require(type(value) is dict and set(value) == set(cls.__dataclass_fields__))
    return value


def _spec(payload):
    return CsvReadSpec.from_json(payload).to_dict()


def materialization_config_id(snapshot, read_spec_json, inspection_id, limits, execution_code_id, *, inspection_sha256, max_output_bytes,
                              execution_runtime_id):
    """생성 승인이 고정해야 할 입력·해석·검사 증거·코드·실행 런타임·자원 서명을 산출한다."""
    _require(type(snapshot) is Snapshot and type(limits) is WorkerLimits)
    _hash(inspection_id)
    _hash(execution_code_id)
    _hash(execution_runtime_id)
    from .tabular_input_worker import build_packet
    return _digest(build_packet("materialize", asdict(snapshot), _spec(read_spec_json), asdict(limits), execution_code_id,
                                runtime_id=execution_runtime_id, inspection_id=inspection_id, inspection_sha256=inspection_sha256, max_output_bytes=max_output_bytes))


@dataclass(frozen=True)
class TabularSourceContract:
    """파일 위치가 아닌 승인한 해석과 내용·생성 증거를 기준으로 표를 식별한다."""

    snapshot_directory: str
    snapshot: Snapshot
    bundle_directory: str
    bundle: BundleRef
    read_spec_json: str
    inspection_id: str
    materialization: CommittedArtifact
    limits: WorkerLimits
    execution_code_id: str
    inspection_sha256: str
    max_output_bytes: int
    # 생성 승인에 결합한 공유 런타임 구성 ID. 이 필드가 없는 이전 계약은 복원하지 않는다.
    execution_runtime_id: str
    loader_id: str = "delimited_v1"
    loader_version: str = "1.0.0"
    policy_version: str = POLICY_VERSION
    schema_version: str = "tabular_source_v2"

    def __post_init__(self):
        _require(type(self.snapshot) is Snapshot and type(self.bundle) is BundleRef)
        _require(type(self.materialization) is CommittedArtifact and type(self.limits) is WorkerLimits)
        for value in (self.snapshot_directory, self.bundle_directory):
            _require(type(value) is str and Path(value).is_absolute())
        _require((self.loader_id, self.loader_version, self.policy_version, self.schema_version)
                 == ("delimited_v1", "1.0.0", POLICY_VERSION, "tabular_source_v2"))
        self.materialization_config_id

    @property
    def materialization_config_id(self):
        """묶음 생성 전 승인 인자와 대조할 설정 식별값이다."""
        return materialization_config_id(self.snapshot, self.read_spec_json, self.inspection_id,
                                         self.limits, self.execution_code_id, inspection_sha256=self.inspection_sha256,
                                         max_output_bytes=self.max_output_bytes, execution_runtime_id=self.execution_runtime_id)

    @property
    def source_id(self):
        """동일 바이트라도 해석/생성 결과가 다르면 다른 입력으로 식별한다."""
        return "tabular_source:" + _digest(self.packet())

    def packet(self):
        """경로·승인 DB를 제외한 worker용 고정 내용 식별 정보를 반환한다."""
        return {"schema_version": self.schema_version, "snapshot": asdict(self.snapshot), "bundle": asdict(self.bundle),
                "read_spec": _spec(self.read_spec_json), "inspection_id": self.inspection_id,
                "inspection_sha256": self.inspection_sha256, "max_output_bytes": self.max_output_bytes,
                "loader_id": self.loader_id, "loader_version": self.loader_version, "policy_version": self.policy_version,
                "materialization_config_id": self.materialization_config_id}

    def check_input(self):
        """생성 실행의 입력 저장소 보호와 생성 승인 소비·커밋, snapshot·묶음·해석·출처 연결을 매번 다시 확인한다.

        입력 저장소 루트(<input_runs>)를 보유한 채 action 폴더·실행 기록 트리의 소유자·권한을 검사한 뒤 기존 대조를 한다.
        해시·DB 대조만으로 권한 보호를 대신하지 않는다. 사용 구간 전체의 상위 경로 고정은 호출하는 작업 잠금(task_lock)이 담당한다.
        """
        from .protected_store import StoreUnavailable, check_object, check_tree, store_lease, trusted_principals
        run = Path(self.materialization.run_directory)
        trusted = trusted_principals()
        try:
            with store_lease(run.parent.parent, trusted):
                _require(run.parent.name == "materialize")
                if not (check_object(run.parent, trusted) and check_tree(run, trusted)):
                    raise StoreUnavailable("INPUT_STORE_PERMISSION_INVALID")
                return self._check_input()
        except StoreUnavailable:
            raise StoreUnavailable("INPUT_STORE_PERMISSION_INVALID") from None

    def _check_input(self):
        self.materialization.check()
        scope = self.materialization.scope
        _require((scope.stage, scope.tool_id, scope.source_id, scope.config_id, scope.policy_version)
                 == ("ingest", "run_ingest", self.snapshot.source_id, self.materialization_config_id, POLICY_VERSION))
        root = _root(self.snapshot_directory)
        _require(str(root) == self.snapshot_directory and verify_snapshot(root, self.snapshot))
        directory = _root(self.bundle_directory)
        _require(directory == self.materialization.directory / "table")
        _require(self.bundle.size_bytes <= self.max_output_bytes)
        inspect_bundle(directory, expected=self.bundle, max_bytes=self.bundle.size_bytes)
        provenance = read_bundle_provenance(directory, expected=self.bundle)
        expected = {"source_snapshot_sha256": self.snapshot.sha256, "source_snapshot_size_bytes": self.snapshot.size_bytes,
                    "loader_id": self.loader_id, "loader_version": self.loader_version,
                    "read_spec": _spec(self.read_spec_json), "inspection_id": self.inspection_id,
                    "inspection_sha256": self.inspection_sha256, "policy_version": self.policy_version}
        _require(all(provenance.get(key) == value for key, value in expected.items()))
        return True

    kind = "generated"

    @property
    def origin(self):
        """원래 생성 출처(입력 해석·snapshot 사실의 근거). 원래 표는 자기 자신이다."""
        return self

    @property
    def commit(self):
        """묶음을 만든 승인·커밋 증거."""
        return self.materialization

    @property
    def run_directory(self):
        return self.materialization.run_directory

    @property
    def protected_directories(self):
        """worker가 쓰면 안 되는 출처 경로(묶음·snapshot)."""
        return (Path(self.bundle_directory), Path(self.snapshot_directory))

    def to_dict(self):
        """로컬 저장용 계약이며 반환값은 모델 전송 자료가 아니다."""
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        """정적 계약 타입만 복원하며 복원 자체는 승인·실행을 하지 않는다."""
        data = dict(_dict(value, cls))
        for key, item_type in (("snapshot", Snapshot), ("limits", WorkerLimits), ("materialization", CommittedArtifact)):
            data[key] = item_type(**_dict(data[key], item_type))
        data["bundle"] = BundleRef.from_dict(data["bundle"])
        return cls(**data)

    def to_json(self):
        """중복 키를 만들지 않는 정규 JSON으로 로컬 계약을 직렬화한다."""
        return _json(self.to_dict())

    @classmethod
    def from_json(cls, payload):
        """중복 키·비표준 숫자·크기 초과를 거부한 뒤 계약을 복원한다."""
        return cls.from_dict(loads(payload, MAX_CONTRACT_BYTES))


@dataclass(frozen=True)
class TimeRestoredSource:
    """시간 결측을 복원한 작업용 표(파생 표). 원래 생성 표·커밋된 적용 실행·파생 묶음·규칙·확인한 미리보기 지문에 결합한다.

    식별값은 경로가 아닌 내용(부모 출처·묶음·규칙·미리보기·적용 설정)으로 정한다. 확인(check_input)은 부모 출처·적용 승인 소비·
    커밋·저장소 보호·묶음·출처 정보를 매번 다시 대조한다. 원래 생성 표는 바뀌지 않는다.
    """

    parent: TabularSourceContract
    bundle_directory: str
    bundle: BundleRef
    application: CommittedArtifact
    rules_json: str
    preview_sha256: str
    restoration_digest: str
    restored_count: int
    limits: WorkerLimits
    execution_code_id: str
    execution_runtime_id: str
    max_output_bytes: int
    policy_version: str = TIME_POLICY_VERSION
    schema_version: str = "tabular_time_source_v1"
    kind = "time_restored"

    def __post_init__(self):
        _require(type(self.parent) is TabularSourceContract and type(self.bundle) is BundleRef
                 and type(self.application) is CommittedArtifact and type(self.limits) is WorkerLimits)
        _require(type(self.bundle_directory) is str and Path(self.bundle_directory).is_absolute())
        _require(type(self.restored_count) is int and self.restored_count > 0)
        _hash(self.restoration_digest)
        _require((self.policy_version, self.schema_version) == (TIME_POLICY_VERSION, "tabular_time_source_v1"))
        self.application_config_id

    @property
    def rules(self):
        return loads(self.rules_json, 65536)

    @property
    def application_config_id(self):
        """적용 승인 인자와 대조할 설정 식별값이다."""
        from .tabular_time_worker import build_packet
        return _digest(build_packet("apply", self.parent.source_id, asdict(self.parent.bundle), self.rules, asdict(self.limits),
                                    self.execution_code_id, runtime_id=self.execution_runtime_id,
                                    max_output_bytes=self.max_output_bytes, preview_sha256=self.preview_sha256))

    @property
    def rules_signature(self):
        return _digest(self.rules)

    @property
    def origin(self):
        """원래 생성 출처(입력 해석·snapshot 사실의 근거)."""
        return self.parent

    @property
    def commit(self):
        """파생 묶음을 만든 적용 승인·커밋 증거."""
        return self.application

    @property
    def run_directory(self):
        return self.application.run_directory

    @property
    def protected_directories(self):
        """worker가 쓰면 안 되는 출처 경로(파생 묶음·부모 묶음·부모 snapshot)."""
        return (Path(self.bundle_directory), *self.parent.protected_directories)

    def packet(self):
        """경로·승인 DB를 제외한 worker용 내용 식별 정보다."""
        return {"schema_version": self.schema_version, "parent_source_id": self.parent.source_id, "bundle": asdict(self.bundle),
                "rules": self.rules, "rules_signature": self.rules_signature, "preview_sha256": self.preview_sha256,
                "restoration_digest": self.restoration_digest, "restored_count": self.restored_count,
                "policy_version": self.policy_version, "application_config_id": self.application_config_id}

    @property
    def source_id(self):
        return "tabular_time_source:" + _digest(self.packet())

    def check_input(self):
        """부모 출처와 적용 실행의 저장소 보호·승인 소비·커밋, 파생 묶음·출처 정보를 다시 확인한다."""
        from .protected_store import StoreUnavailable, check_object, check_tree, store_lease, trusted_principals
        self.parent.check_input()
        run = Path(self.application.run_directory)
        trusted = trusted_principals()
        try:
            with store_lease(run.parent.parent, trusted):
                _require(run.parent.name == "apply")
                if not (check_object(run.parent, trusted) and check_tree(run, trusted)):
                    raise StoreUnavailable("TIME_STORE_PERMISSION_INVALID")
                return self._check()
        except StoreUnavailable:
            raise StoreUnavailable("TIME_STORE_PERMISSION_INVALID") from None

    def _check(self):
        self.application.check()
        scope = self.application.scope
        _require((scope.stage, scope.tool_id, scope.source_id, scope.config_id, scope.policy_version)
                 == ("ingest", "run_ingest", self.parent.source_id, self.application_config_id, TIME_POLICY_VERSION))
        directory = _root(self.bundle_directory)
        _require(directory == self.application.directory / "table" and self.bundle.size_bytes <= self.max_output_bytes)
        inspect_bundle(directory, expected=self.bundle, max_bytes=self.bundle.size_bytes)
        provenance = read_bundle_provenance(directory, expected=self.bundle)
        expected = {"parent_source_id": self.parent.source_id, "rules_signature": self.rules_signature,
                    "preview_sha256": self.preview_sha256, "restoration_digest": self.restoration_digest,
                    "restored_count": self.restored_count, "policy_version": self.policy_version}
        _require(all(provenance.get(key) == value for key, value in expected.items()))
        return True

    def to_dict(self):
        """로컬 저장용 계약이며 모델 전송 자료가 아니다."""
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        """정적 계약 타입만 복원하며 복원 자체는 승인·실행을 하지 않는다."""
        data = dict(_dict(value, cls))
        data["parent"] = TabularSourceContract.from_dict(data["parent"])
        data["bundle"] = BundleRef.from_dict(data["bundle"])
        for key, item_type in (("application", CommittedArtifact), ("limits", WorkerLimits)):
            data[key] = item_type(**_dict(data[key], item_type))
        return cls(**data)


SOURCE_TYPES = (TabularSourceContract, TimeRestoredSource)


def source_from_dict(value):
    """저장된 표형 출처를 schema_version으로만 골라 복원한다. 등록되지 않은 형식은 거부한다."""
    _require(type(value) is dict)
    kinds = {"tabular_source_v2": TabularSourceContract, "tabular_time_source_v1": TimeRestoredSource}
    _require(value.get("schema_version") in kinds)
    return kinds[value["schema_version"]].from_dict(value)


@dataclass(frozen=True)
class TabularEdaInputContract:
    """일반 EDA/분할의 필수 프로파일을 v2 출처와 결합한다."""

    source: TabularSourceContract
    profile_json: str
    limits: WorkerLimits
    schema_version: str = "tabular_eda_input_v2"

    def __post_init__(self):
        _require(type(self.source) in SOURCE_TYPES and type(self.limits) is WorkerLimits)
        _require(self.schema_version == "tabular_eda_input_v2" and self.profile.adapter_id == ADAPTER_ID)
        _require(all(getattr(self.limits, key) <= getattr(self.source.limits, key) for key in WorkerLimits.__dataclass_fields__))

    @property
    def profile(self):
        """제한된 JSON에서 역할·품질·분할 설정을 복원한다."""
        return profile_from_dict(loads(self.profile_json, MAX_CONTRACT_BYTES))

    @property
    def source_id(self):
        return self.source.source_id

    @property
    def contract_id(self):
        return _digest({"source": self.source.packet(), "profile": self.profile.to_dict(), "limits": asdict(self.limits),
                        "schema_version": self.schema_version})

    def check_input(self):
        """필수 컬럼이 실제 승인된 스키마에 있는지 검증한다. 역할을 자동 변경하지 않는다."""
        self.source.check_input()
        schema = read_bundle_schema(self.source.bundle_directory, expected=self.source.bundle)
        _require(set(self.profile.roles.required_columns).issubset(column["name"] for column in schema["columns"]))
        return True

    def to_dict(self):
        """로컬 계약 저장용 값을 반환한다."""
        return {"source": self.source.to_dict(), "profile_json": self.profile_json,
                "limits": asdict(self.limits), "schema_version": self.schema_version}

    @classmethod
    def from_dict(cls, value):
        """허용된 v2 출처와 자원 계약만 복원한다."""
        data = dict(_dict(value, cls))
        data["source"] = source_from_dict(data["source"])
        data["limits"] = WorkerLimits(**_dict(data["limits"], WorkerLimits))
        return cls(**data)


@dataclass(frozen=True)
class TabularPartitionInputContract:
    """확정 분할·커밋된 export·원래 행 위치에 묶인 Train/Validation 표다."""

    split: ConfirmedSplit
    export: CommittedArtifact
    partition: str
    bundle: BundleRef
    roles_json: str
    parent_source_id: str
    schema_version: str = "tabular_partition_input_v2"

    def __post_init__(self):
        _require(type(self.split) is ConfirmedSplit and type(self.export) is CommittedArtifact and type(self.bundle) is BundleRef)
        _require(self.partition in ("train", "validation") and self.schema_version == "tabular_partition_input_v2")
        _require(type(self.parent_source_id) is str and re.fullmatch(SOURCE_ID_PATTERN, self.parent_source_id) is not None)
        self.roles

    @property
    def roles(self):
        value = loads(self.roles_json, MAX_CONTRACT_BYTES)
        _require(set(value) == set(ColumnRoles.__dataclass_fields__))
        for key in ("numeric", "categorical", "identifiers"):
            _require(type(value[key]) is list)
            value[key] = tuple(value[key])
        return ColumnRoles(**value)

    @property
    def bundle_directory(self):
        return self.export.directory / self.partition

    @property
    def row_positions(self):
        return self.split.positions(self.partition)

    @property
    def contract_id(self):
        return _digest(asdict(self))

    @property
    def source_id(self):
        return "tabular_partition:" + self.contract_id

    def check(self):
        """자기 선언이 아닌 승인·커밋·분할·내보내기 영수증을 재대조한다."""
        return check_typed_partition(self.split, self.export, self.partition, self.bundle, self.parent_source_id, self.roles,
                                     self.row_positions)

    def to_dict(self):
        """로컬 구간 계약을 JSON 호환 값으로 반환한다."""
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        """임의 객체나 버전 downgrade 없이 정적 증거 타입만 복원한다."""
        data = dict(_dict(value, cls))
        split = dict(_dict(data["split"], ConfirmedSplit))
        split["artifact"] = CommittedArtifact(**_dict(split["artifact"], CommittedArtifact))
        data["split"] = ConfirmedSplit(**split)
        data["export"] = CommittedArtifact(**_dict(data["export"], CommittedArtifact))
        data["bundle"] = BundleRef.from_dict(data["bundle"])
        return cls(**data)


# ==========================================
# typed 내보내기 구간 검사(Train·Validation 입력 계약과 Test 읽기 결합이 공유)
# - 구간 목록은 승인 scope 정책으로 정한다: v4는 Test 포함 필수, 그 밖(이전 v2)은 Train·Validation만.
# - Test는 후보·적용 입력 계약(TabularPartitionInputContract)으로 만들 수 없다. 이 함수만 읽기 결합에 쓴다.
# ==========================================

def check_typed_partition(split, export, partition, bundle, parent_source_id, roles, row_positions):
    """확정 분할·커밋 export·영수증·묶음 지문·원래 행 위치·계보를 대조한다.

    row_positions는 호출자가 선언한 구간 행 위치다(입력 계약은 자기 속성, Test 읽기 결합은 확정 분할 위치). 영수증·묶음 바이트의
    실제 위치와 같아야 한다.
    """
    split.check()
    export.check()
    _require(split.artifact.scope.source_id == export.scope.source_id == parent_source_id)
    _require((export.scope.stage, export.scope.tool_id) == ("ingest", "run_ingest"))
    current = export.scope.policy_version == "partition_export_v4"
    names = {"train", "validation", "test"} if current else {"train", "validation"}
    _require(partition in names)
    root = _root(export.directory)
    _require({path.name for path in root.iterdir()} == {"partition_exports.json", "AGENT_COMPLETE.json", *names})
    receipt = read_metadata(root / "partition_exports.json")
    _require(set(receipt) == {"schema_version", "split_evidence_id", "source_id", "roles", "partitions"})
    _require(receipt["schema_version"] == ("partition_exports_v4" if current else "partition_exports_v2")
             and receipt["source_id"] == parent_source_id)
    _require(receipt["split_evidence_id"] == split.signature and receipt["roles"] == json.loads(_json(asdict(roles))))
    _require(type(receipt["partitions"]) is dict and set(receipt["partitions"]) == names)
    positions_expected = _digest(list(row_positions))
    record = receipt["partitions"][partition]
    _require(type(record) is dict and set(record) == {"bundle", "row_positions_sha256"})
    _require(BundleRef.from_dict(record["bundle"]) == bundle)
    _require(record["row_positions_sha256"] == positions_expected and bundle.rows == len(row_positions))
    directory = export.directory / partition
    inspect_bundle(directory, expected=bundle, max_bytes=bundle.size_bytes)
    # 실제 행 위치는 기대 지문에 묶인 바이트에서 읽는다. 같은 공개 호출 안의 반복 검사는 그 위치의 해시만 공유한다.
    positions = scoped_result(directory, expected=bundle, condition=("row_positions",),
                              compute=lambda: _digest([row[0] for row in iter_bundle_rows(directory, expected=bundle)]))
    _require(positions == positions_expected)
    schema = read_bundle_schema(directory, expected=bundle)
    _require(set(roles.required_columns).issubset(column["name"] for column in schema["columns"]))
    provenance = read_bundle_provenance(directory, expected=bundle)
    _require(provenance.get("parent_source_id") == parent_source_id
             and provenance.get("split_signature") == split.signature
             and provenance.get("row_positions_sha256") == record["row_positions_sha256"])
    return True
