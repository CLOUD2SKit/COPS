from __future__ import annotations
import numpy as np
import xarray as xr
import pytest
from configparser import ConfigParser
from cops.config import ensure_probe_config
from cops.analysis import (
    calculate_particle_image_level1_variables_parallel,
    process_ith_particle_image,
    process_particle_chunk,
    _chunk_ranges_by_particle_count,
    _chunk_ranges_by_slice_count,
)

class MockSPIFAttr:
    start_date = '2026-07-03 00:00:00'
    institution = 'Mock'
    project = 'MockProj'

class MockIMHeader:
    pixels = xr.DataArray(128)
    resolution = xr.DataArray(10)
    instrument_name = '2DS'

def make_synthetic_dataset(num_particles: int) -> xr.Dataset:
    if num_particles == 0:
        return xr.Dataset(
            {
                'image_sec': (('Images',), np.array([], dtype=int)),
                'image_ns': (('Images',), np.array([], dtype=int)),
                'image_len': (('Images',), np.array([], dtype=int)),
                'image': (('Images', 'slice', 'diode'), np.zeros((0, 0, 128), dtype=bool)),
            },
            coords={'Images': np.array([], dtype=int)}
        )

    # Let each particle have 3 slices
    slices_per_particle = 3
    
    # Let's populate some pixels so area is not 0 (0 is particle mask)
    image_data = np.ones((num_particles, slices_per_particle, 128), dtype=bool)
    # Mask some pixels as 0 (particle)
    image_data[:, :, 10:20] = 0

    return xr.Dataset(
        {
            'image_sec': (('Images',), np.arange(num_particles, dtype=int)),
            'image_ns': (('Images',), np.zeros(num_particles, dtype=int)),
            'image_len': (('Images',), np.full(num_particles, slices_per_particle, dtype=int)),
            'image': (('Images', 'slice', 'diode'), image_data),
        },
        coords={'Images': np.arange(num_particles, dtype=int)}
    )


def make_synthetic_dataset_from_lengths(image_lengths: np.ndarray) -> xr.Dataset:
    image_lengths = np.asarray(image_lengths, dtype=int)
    num_particles = len(image_lengths)
    total_slices = int(image_lengths.sum())

    image_data = np.ones((total_slices, 128), dtype=bool)
    slice_start = 0
    for ip, n_slices in enumerate(image_lengths):
        diode_start = 8 + (ip % 48)
        diode_end = min(diode_start + 6 + (ip % 9), 128)
        image_data[slice_start:slice_start + n_slices, diode_start:diode_end] = 0
        slice_start += n_slices

    return xr.Dataset(
        {
            'image_sec': (('Images',), np.arange(num_particles, dtype=int)),
            'image_ns': (('Images',), np.zeros(num_particles, dtype=int)),
            'image_len': (('Images',), image_lengths),
            'image': (('imagelen',), image_data.reshape(-1)),
        },
        coords={
            'Images': np.arange(num_particles, dtype=int),
            'imagelen': np.arange(total_slices * 128, dtype=int),
        }
    )


def chunk_slice_loads(chunks: list[tuple[int, int]], cumsum: np.ndarray) -> np.ndarray:
    loads = []
    for start_ip, end_ip in chunks:
        start_slice = 0 if start_ip == 0 else cumsum[start_ip - 1]
        end_slice = cumsum[end_ip - 1]
        loads.append(end_slice - start_slice)
    return np.asarray(loads, dtype=np.int64)


def test_chunked_output_equivalence():
    # Make a synthetic dataset with 12 particles
    ds_images = make_synthetic_dataset(12)
    
    # Configure with iRectEllipse=1 and iCalcAllDiodeStats=1 to verify vector-valued fields
    parser = ConfigParser()
    ensure_probe_config(parser)
    if not parser.has_section('particle_image_processing'):
        parser.add_section('particle_image_processing')
    parser.set('particle_image_processing', 'iRectEllipse', '1')
    parser.set('particle_image_processing', 'iCalcAllDiodeStats', '1')

    # Run serial
    ds_serial = calculate_particle_image_level1_variables_parallel(
        MockSPIFAttr(), MockIMHeader(), ds_images, parser,
        num_workers=1, parallel_method='serial'
    )

    # Run parallel with concurrent_futures
    ds_parallel = calculate_particle_image_level1_variables_parallel(
        MockSPIFAttr(), MockIMHeader(), ds_images, parser,
        num_workers=3, parallel_method='concurrent_futures'
    )

    # Assert equivalent dimensions and coordinates
    assert ds_serial.sizes['particle'] == 12
    assert ds_parallel.sizes['particle'] == 12
    
    for coord in ds_serial.coords:
        assert coord in ds_parallel
        xr.testing.assert_allclose(ds_serial[coord], ds_parallel[coord])
    
    # Assert equivalent variables and values (including vector-valued variables like ParticleDiodeStats)
    for var in ds_serial.data_vars:
        assert var in ds_parallel
        xr.testing.assert_allclose(ds_serial[var], ds_parallel[var])


def test_chunked_output_equivalence_random_slice_lengths():
    rng = np.random.default_rng(20260704)
    image_lengths = rng.integers(1, 18, size=96, dtype=np.int32)
    image_lengths[::11] *= 5
    ds_images = make_synthetic_dataset_from_lengths(image_lengths)

    parser = ConfigParser()
    ensure_probe_config(parser)
    if not parser.has_section('particle_image_processing'):
        parser.add_section('particle_image_processing')
    parser.set('particle_image_processing', 'iRectEllipse', '1')
    parser.set('particle_image_processing', 'iCalcAllDiodeStats', '1')

    ds_serial = calculate_particle_image_level1_variables_parallel(
        MockSPIFAttr(), MockIMHeader(), ds_images, parser,
        num_workers=1, parallel_method='serial'
    )
    ds_parallel_slice = calculate_particle_image_level1_variables_parallel(
        MockSPIFAttr(), MockIMHeader(), ds_images, parser,
        num_workers=4, parallel_method='concurrent_futures',
        chunking_method='slice_count'
    )
    ds_parallel_particle = calculate_particle_image_level1_variables_parallel(
        MockSPIFAttr(), MockIMHeader(), ds_images, parser,
        num_workers=4, parallel_method='concurrent_futures',
        chunking_method='particle_count'
    )
    ds_parallel_legacy = calculate_particle_image_level1_variables_parallel(
        MockSPIFAttr(), MockIMHeader(), ds_images, parser,
        num_workers=4, parallel_method='concurrent_futures',
        chunking_method='legacy_one_particle'
    )

    assert ds_serial.sizes['particle'] == len(image_lengths)
    assert ds_parallel_slice.sizes['particle'] == len(image_lengths)
    assert ds_parallel_particle.sizes['particle'] == len(image_lengths)
    assert ds_parallel_legacy.sizes['particle'] == len(image_lengths)
    for ds_parallel in (ds_parallel_slice, ds_parallel_particle, ds_parallel_legacy):
        for coord in ds_serial.coords:
            assert coord in ds_parallel
            xr.testing.assert_allclose(ds_serial[coord], ds_parallel[coord])
        for var in ds_serial.data_vars:
            assert var in ds_parallel
            xr.testing.assert_allclose(ds_serial[var], ds_parallel[var])


def test_chunk_size_edge_cases():
    config = ensure_probe_config(ConfigParser())

    # Case 1: 0 particles
    ds_0 = make_synthetic_dataset(0)
    ds_out_0 = calculate_particle_image_level1_variables_parallel(
        MockSPIFAttr(), MockIMHeader(), ds_0, config,
        num_workers=4, parallel_method='concurrent_futures'
    )
    assert ds_out_0.sizes['particle'] == 0

    # Case 2: 1 particle
    ds_1 = make_synthetic_dataset(1)
    ds_out_1 = calculate_particle_image_level1_variables_parallel(
        MockSPIFAttr(), MockIMHeader(), ds_1, config,
        num_workers=4, parallel_method='concurrent_futures'
    )
    assert ds_out_1.sizes['particle'] == 1

    # Case 3: Fewer particles than workers (e.g., 2 particles, 4 workers)
    ds_fewer = make_synthetic_dataset(2)
    ds_out_fewer = calculate_particle_image_level1_variables_parallel(
        MockSPIFAttr(), MockIMHeader(), ds_fewer, config,
        num_workers=4, parallel_method='concurrent_futures'
    )
    assert ds_out_fewer.sizes['particle'] == 2

    # Case 4: Particle count not cleanly divisible by worker count (e.g., 7 particles, 3 workers)
    ds_indivisible = make_synthetic_dataset(7)
    ds_out_indivisible = calculate_particle_image_level1_variables_parallel(
        MockSPIFAttr(), MockIMHeader(), ds_indivisible, config,
        num_workers=3, parallel_method='concurrent_futures'
    )
    assert ds_out_indivisible.sizes['particle'] == 7


@pytest.mark.parametrize(
    "chunking_method",
    ["slice_count", "particle_count", "legacy_one_particle"],
)
def test_image_debug_progress_includes_total(
    chunking_method,
    cops_caplog,
):
    config = ensure_probe_config(ConfigParser())
    ds_images = make_synthetic_dataset(3)

    with cops_caplog.at_level("DEBUG", logger="cops.analysis"):
        calculate_particle_image_level1_variables_parallel(
            MockSPIFAttr(),
            MockIMHeader(),
            ds_images,
            config,
            num_workers=1,
            parallel_method="serial",
            chunking_method=chunking_method,
        )

    messages = [
        record.getMessage()
        for record in cops_caplog.records
        if "processing image" in record.getMessage()
    ]
    assert len(messages) == 2
    assert "processing image 1/3" in messages[0]
    assert "processing image 3/3" in messages[1]


def test_image_debug_progress_logs_thousandth_image(cops_caplog):
    ds_images = make_synthetic_dataset(1)
    image_buffer = ds_images.image.isel(Images=0)

    with cops_caplog.at_level("DEBUG", logger="cops.analysis"):
        process_ith_particle_image(
            999,
            0.0,
            0,
            0,
            0.0,
            image_buffer,
            0.01,
            128,
            total_images=1005,
        )

    messages = [
        record.getMessage()
        for record in cops_caplog.records
        if "processing image" in record.getMessage()
    ]
    assert len(messages) == 1
    assert "processing image 1000/1005" in messages[0]


def test_direct_chunk_vs_individual():
    # Construct a small dataset with 3 particles
    num_particles = 3
    ds_images = make_synthetic_dataset(num_particles)
    
    # Extract slices
    image_len = ds_images.image_len
    cumsum = image_len.cumsum().values
    slice_starts = np.insert(cumsum, 0, 0)[:-1]
    slice_ends = cumsum
    
    diode_size = 10.0
    diode_num = 128
    particle_mask = 0
    iRectEllipse = 1
    iCalcAllDiodeStats = 1
    
    # 1. Run process_ith_particle_image individually
    individual_results = []
    for ip in range(num_particles):
        img_slice = ds_images.image.data.reshape(-1, diode_num)[slice_starts[ip]:slice_ends[ip], :]
        image_buffer = xr.DataArray(
            img_slice,
            dims=('slice', 'diode'),
            coords={'slice': np.arange(img_slice.shape[0]), 'diode': np.arange(diode_num)}
        )
        res = process_ith_particle_image(
            ip,
            ip * 1.0, # time
            ip * 1.0, # time_sec
            0, # time_ns
            0.1, # InterArrivalTime
            image_buffer,
            diode_size,
            diode_num,
            particle_mask,
            iRectEllipse,
            iCalcAllDiodeStats
        )
        individual_results.append(res)
        
    # 2. Run process_particle_chunk
    chunk_images_numpy = ds_images.image.data.reshape(-1, diode_num)[slice_starts[0]:slice_ends[num_particles - 1], :]
    local_slice_starts = slice_starts[:num_particles] - slice_starts[0]
    local_slice_ends = slice_ends[:num_particles] - slice_starts[0]
    
    chunk_results = process_particle_chunk(
        chunk_id=0,
        start_idx=0,
        end_idx=num_particles,
        chunk_images_numpy=chunk_images_numpy,
        local_slice_starts=local_slice_starts,
        local_slice_ends=local_slice_ends,
        times_local=np.arange(num_particles, dtype=float),
        times_sec_local=np.arange(num_particles, dtype=float),
        times_ns_local=np.zeros(num_particles, dtype=int),
        inter_arrival_times_local=np.full(num_particles, 0.1),
        diode_size=diode_size,
        diode_num=diode_num,
        particle_mask=particle_mask,
        iRectEllipse=iRectEllipse,
        iCalcAllDiodeStats=iCalcAllDiodeStats
    )
    
    # Compare results directly
    assert len(individual_results) == len(chunk_results)
    for ind_res, chk_res in zip(individual_results, chunk_results):
        assert ind_res.keys() == chk_res.keys()
        for key in ind_res:
            if isinstance(ind_res[key], np.ndarray):
                np.testing.assert_allclose(ind_res[key], chk_res[key])
            else:
                assert ind_res[key] == chk_res[key]


def test_invalid_num_workers():
    config = ensure_probe_config(ConfigParser())
    ds = make_synthetic_dataset(3)
    with pytest.raises(ValueError, match="num_workers must be >= 1"):
        calculate_particle_image_level1_variables_parallel(
            MockSPIFAttr(), MockIMHeader(), ds, config,
            num_workers=0
        )


def test_invalid_chunking_method():
    config = ensure_probe_config(ConfigParser())
    ds = make_synthetic_dataset(3)
    with pytest.raises(ValueError, match="chunking_method must be 'slice_count', 'particle_count', or 'legacy_one_particle'"):
        calculate_particle_image_level1_variables_parallel(
            MockSPIFAttr(), MockIMHeader(), ds, config,
            num_workers=1,
            parallel_method='serial',
            chunking_method='bad_method'
        )


def test_slice_count_chunking_exact_boundaries():
    image_lengths = np.full(12, 3, dtype=np.int64)
    cumsum = image_lengths.cumsum()

    chunks = _chunk_ranges_by_slice_count(cumsum, 4)
    loads = chunk_slice_loads(chunks, cumsum)

    assert chunks == [(0, 3), (3, 6), (6, 9), (9, 12)]
    np.testing.assert_array_equal(loads, np.array([9, 9, 9, 9]))


def test_million_particle_random_slice_partitioning_comparison():
    rng = np.random.default_rng(20260704)
    particle_count = 1_000_000
    num_workers = 16
    chunk_count = num_workers * 4

    block_size = 5_000
    n_blocks = (particle_count + block_size - 1) // block_size
    block_scales = rng.choice(
        np.array([1, 2, 4, 8, 16, 32], dtype=np.int32),
        size=n_blocks,
        p=np.array([0.45, 0.24, 0.14, 0.09, 0.05, 0.03]),
    )
    scales = np.repeat(block_scales, block_size)[:particle_count]
    base_lengths = rng.integers(1, 18, size=particle_count, dtype=np.int32)
    image_lengths = np.clip(base_lengths * scales, 1, 512).astype(np.int64)
    cumsum = image_lengths.cumsum()

    original_task_count = particle_count
    particle_chunks = _chunk_ranges_by_particle_count(particle_count, chunk_count)
    slice_chunks = _chunk_ranges_by_slice_count(cumsum, chunk_count)

    particle_loads = chunk_slice_loads(particle_chunks, cumsum)
    slice_loads = chunk_slice_loads(slice_chunks, cumsum)

    particle_imbalance = particle_loads.max() / particle_loads.mean()
    slice_imbalance = slice_loads.max() / slice_loads.mean()

    assert original_task_count == 1_000_000
    assert len(particle_chunks) == chunk_count
    assert len(slice_chunks) <= chunk_count
    assert len(slice_chunks) >= num_workers
    assert sorted(particle_chunks) == particle_chunks
    assert sorted(slice_chunks) == slice_chunks
    assert particle_chunks[0][0] == 0
    assert particle_chunks[-1][1] == particle_count
    assert slice_chunks[0][0] == 0
    assert slice_chunks[-1][1] == particle_count
    assert particle_loads.sum() == image_lengths.sum()
    assert slice_loads.sum() == image_lengths.sum()
    assert slice_imbalance < particle_imbalance
    assert slice_imbalance < 1.05
