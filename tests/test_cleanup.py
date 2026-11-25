from __future__ import annotations
import sys
import pytest
from unittest.mock import MagicMock, patch

# Pre-import cops.analysis to populate sys.modules and avoid dependency/cv2 import issues
# during dynamic sys.modules patching.
import cops.analysis
from cops.analysis import parallel_processing_images, parallel_processing_DatasetGroupBy

def test_cleanup_pathos():
    mock_pool = MagicMock()
    mock_pool_cls = MagicMock(return_value=mock_pool)
    
    mock_pathos = MagicMock()
    mock_pathos_multiprocessing = MagicMock()
    mock_pathos.multiprocessing = mock_pathos_multiprocessing
    mock_pathos_multiprocessing.ProcessingPool = mock_pool_cls
    
    with patch.dict("sys.modules", {"pathos": mock_pathos, "pathos.multiprocessing": mock_pathos_multiprocessing}):
        # Test images helper raises exception but cleans up pool
        mock_pool.map.side_effect = Exception("Simulated map error")
        with pytest.raises(Exception, match="Simulated map error"):
            parallel_processing_images([("args",)], num_workers=2, parallel_method="pathos")
            
        mock_pool.close.assert_called_once()
        mock_pool.join.assert_called_once()
        mock_pool.clear.assert_called_once()
        
        # Reset mocks
        mock_pool.reset_mock()
        
        # Test groupby helper raises exception but cleans up pool
        mock_pool.map.side_effect = Exception("Simulated map error 2")
        with pytest.raises(Exception, match="Simulated map error 2"):
            parallel_processing_DatasetGroupBy([MagicMock()], num_workers=2, parallel_method="pathos")
            
        mock_pool.close.assert_called_once()
        mock_pool.join.assert_called_once()
        mock_pool.clear.assert_called_once()


def test_cleanup_dask():
    mock_client = MagicMock()
    mock_client_cls = MagicMock(return_value=mock_client)
    
    mock_dask = MagicMock()
    mock_dask_distributed = MagicMock()
    mock_dask.distributed = mock_dask_distributed
    mock_dask_distributed.Client = mock_client_cls
    
    with patch.dict("sys.modules", {"dask": mock_dask, "dask.distributed": mock_dask_distributed}):
        # Test images helper raises exception but cleans up client
        mock_client.submit.side_effect = Exception("Simulated submit error")
        with pytest.raises(Exception, match="Simulated submit error"):
            parallel_processing_images([("args",)], num_workers=2, parallel_method="dask")
            
        mock_client.close.assert_called_once()
        
        # Reset mock
        mock_client.reset_mock()
        
        # Test groupby helper raises exception but cleans up client
        mock_client.submit.side_effect = Exception("Simulated submit error 2")
        with pytest.raises(Exception, match="Simulated submit error 2"):
            parallel_processing_DatasetGroupBy([MagicMock()], num_workers=2, parallel_method="dask")
            
        mock_client.close.assert_called_once()


def test_cleanup_ray():
    mock_ray = MagicMock()
    # Ray behaves as: is_initialized() -> False -> calls init() -> shutdown() in finally
    mock_ray.is_initialized.return_value = False
    
    with patch.dict("sys.modules", {"ray": mock_ray}):
        # Test images helper
        mock_ray.get.side_effect = Exception("Simulated Ray error")
        with pytest.raises(Exception, match="Simulated Ray error"):
            parallel_processing_images([("args",)], num_workers=2, parallel_method="ray")
            
        mock_ray.init.assert_called_once_with(num_cpus=2)
        mock_ray.shutdown.assert_called_once()
        
        # Reset mock
        mock_ray.reset_mock()
        mock_ray.is_initialized.return_value = False
        
        # Test groupby helper
        mock_ray.get.side_effect = Exception("Simulated Ray error 2")
        with pytest.raises(Exception, match="Simulated Ray error 2"):
            parallel_processing_DatasetGroupBy([MagicMock()], num_workers=2, parallel_method="ray")
            
        mock_ray.init.assert_called_once_with(num_cpus=2)
        mock_ray.shutdown.assert_called_once()

        # Test Ray not shutdown if it was already initialized
        mock_ray.reset_mock()
        mock_ray.get.side_effect = None  # Clear side effect to prevent raising in next call
        mock_ray.is_initialized.return_value = True
        
        # Should not call init or shutdown
        mock_ray.get.return_value = []
        parallel_processing_images([], num_workers=2, parallel_method="ray")
        mock_ray.init.assert_not_called()
        mock_ray.shutdown.assert_not_called()
