from torchvision.models import ResNet18_Weights

from fjord.data import WNID_TO_IMAGENET

EXPECTED_NAMES = {
    0: "tench", 217: "English springer", 482: "cassette player", 491: "chain saw",
    497: "church", 566: "French horn", 569: "garbage truck", 571: "gas pump",
    574: "golf ball", 701: "parachute",
}


def test_wnid_mapping_matches_torchvision_categories():
    cats = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
    assert set(WNID_TO_IMAGENET.values()) == set(EXPECTED_NAMES)
    for idx, name in EXPECTED_NAMES.items():
        assert cats[idx] == name


def test_dev_and_test_partition_val():
    from fjord.data import in_test_set

    ids = [f"val/n01440764/{i}.JPEG" for i in range(2000)]
    assert 800 < sum(map(in_test_set, ids)) < 1200
    assert in_test_set(ids[0]) == in_test_set(ids[0])


def test_imagenet_samples_split_calib_from_dev_and_decode(tmp_path):
    import io

    import pytest
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa
    from PIL import Image

    from fjord import data

    buf = io.BytesIO()
    Image.new("RGB", (300, 400), "red").save(buf, "JPEG")
    (tmp_path / "data").mkdir()
    for shard in range(2):
        pq.write_table(pa.table({"image": [{"bytes": buf.getvalue(), "path": "x"}] * 3, "label": [7, 8, 9]}),
                       tmp_path / "data" / f"validation-{shard:05d}-of-00014.parquet")
    calib = data.imagenet_samples("imagenet-calib", tmp_path, n_shards=2, n_calib=2)
    dev = data.imagenet_samples("imagenet-dev", tmp_path, n_shards=2, n_calib=2)
    assert len(calib) == 2 and len(dev) == 4
    assert not {s.sample_id for s in calib} & {s.sample_id for s in dev}
    assert dev[0].label == 9
    assert data.load(dev[0]).shape == (3, 224, 224)


def _write_shards(root, shards, rows=3):
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    from fjord import data

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "blue").save(buf, "JPEG")
    (root / "data").mkdir(exist_ok=True)
    for shard in shards:
        labels = [100 * shard + j for j in range(rows)]
        pq.write_table(pa.table({"image": [{"bytes": buf.getvalue(), "path": "x"}] * rows, "label": labels}),
                       data.shard_path(shard, root))


def test_test_split_reads_only_test_shards_in_order(tmp_path):
    import pytest
    pytest.importorskip("pyarrow")
    from fjord import data

    assert data.IMAGENET_TEST_SHARDS == tuple(range(4, 14))
    _write_shards(tmp_path, [5, 4])
    out = data.imagenet_samples("imagenet-test", tmp_path, shards=[4, 5])
    assert [s.sample_id for s in out] == [f"imagenet/{i:02d}/{j}" for i in (4, 5) for j in range(3)]
    assert [s.label for s in out] == [400, 401, 402, 500, 501, 502]
    with pytest.raises(ValueError):
        data.imagenet_samples("imagenet-test", tmp_path, shards=[3])
    with pytest.raises(FileNotFoundError):
        data.imagenet_samples("imagenet-test", tmp_path, shards=[6])


def test_iter_shards_yields_one_shard_at_a_time(tmp_path):
    import pytest
    pytest.importorskip("pyarrow")
    from fjord import data

    _write_shards(tmp_path, [4, 5, 6], rows=2)
    seen = [(i, [s.label for s in items]) for i, items in data.iter_shards([6, 4], tmp_path)]
    assert seen == [(6, [600, 601]), (4, [400, 401])]


def test_dev_ids_unchanged_by_shard_parameters(tmp_path):
    import pytest
    pytest.importorskip("pyarrow")
    from fjord import data

    _write_shards(tmp_path, [0, 1, 2, 3], rows=2)
    dev = data.imagenet_samples("imagenet-dev", tmp_path, n_calib=3)
    assert [s.sample_id for s in dev] == ["imagenet/01/1"] + [f"imagenet/{i:02d}/{j}" for i in (2, 3) for j in range(2)]
    later = data.imagenet_samples("imagenet-dev", tmp_path, n_shards=2, n_calib=0, first_shard=2)
    assert [s.sample_id for s in later] == [f"imagenet/{i:02d}/{j}" for i in (2, 3) for j in range(2)]
