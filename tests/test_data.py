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
