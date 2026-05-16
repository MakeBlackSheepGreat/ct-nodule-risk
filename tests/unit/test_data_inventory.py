from src.datasets.inventory import inspect_dataset_roots


def test_inventory_marks_lidc_train_and_lndb_test():
    report = inspect_dataset_roots("configs/paths.example.yml")
    assert report["datasets"]["LIDC-IDRI"]["role"] == "train"
    assert report["datasets"]["LDNb"]["role"] == "external_test"
