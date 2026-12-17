import pytest

from sentinel_x.seeds import DEV_SEEDS, NEXT_TEST_SEED, USED_TEST_SEEDS, check_dev_seed


def test_dev_and_test_seeds_do_not_overlap():
    assert not set(DEV_SEEDS) & set(USED_TEST_SEEDS)


def test_next_test_seed_is_fresh():
    assert NEXT_TEST_SEED == 19
    assert NEXT_TEST_SEED not in USED_TEST_SEEDS and NEXT_TEST_SEED not in DEV_SEEDS


def test_check_dev_seed_refuses_used_test_seeds():
    for seed in DEV_SEEDS:
        check_dev_seed(seed)
    check_dev_seed(None)  # recordings without a seed (empty street)
    with pytest.raises(ValueError, match="T15b"):
        check_dev_seed(17)
