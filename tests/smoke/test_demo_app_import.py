from app.main import analyze_file


def test_demo_module_imports():
    assert callable(analyze_file)
