from qtestdrive.hardware.backends import available_hardware, synthetic_layout


def test_synthetic_layouts_and_fake_backends():
    hardware = available_hardware(10)
    names = {item.name for item in hardware}
    assert {
        "synthetic_line",
        "synthetic_ring",
        "synthetic_grid",
        "synthetic_heavy_hex",
        "synthetic_all_to_all",
        "fake_sherbrooke",
        "fake_kolkata",
    } <= names
    for item in hardware:
        assert item.num_qubits >= 10


def test_layout_connectivity_differs():
    line = synthetic_layout("synthetic_line", 10)
    ring = synthetic_layout("synthetic_ring", 10)
    all_to_all = synthetic_layout("synthetic_all_to_all", 10)
    assert len(line.coupling.get_edges()) < len(ring.coupling.get_edges())
    assert len(all_to_all.coupling.get_edges()) > len(ring.coupling.get_edges())
