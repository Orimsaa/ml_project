"""
Unit Tests สำหรับ data_loader module
"""

import unittest
import pandas as pd
import numpy as np
import os
import sys
import tempfile

# เพิ่ม src path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import DataLoader, load_data


class TestDataLoader(unittest.TestCase):
    """Test cases สำหรับ DataLoader class"""
    
    def setUp(self):
        """Setup สำหรับการทดสอบ"""
        self.loader = DataLoader()
        
        # สร้างข้อมูลตัวอย่าง
        np.random.seed(42)
        self.sample_data = pd.DataFrame({
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(2, 1.5, 100),
            'feature3': np.random.choice(['A', 'B', 'C'], 100),
            'target': np.random.choice([0, 1], 100)
        })
        
        # เพิ่ม missing values
        self.sample_data.loc[0:4, 'feature1'] = np.nan
        self.sample_data.loc[0:2, 'feature3'] = np.nan
        
        # เพิ่ม duplicate rows
        self.sample_data = pd.concat([self.sample_data, self.sample_data.iloc[:3]], ignore_index=True)
    
    def test_init(self):
        """ทดสอบการ initialize DataLoader"""
        self.assertIsNotNone(self.loader.scaler)
        self.assertIsNotNone(self.loader.label_encoder)
    
    def test_load_csv_success(self):
        """ทดสอบการโหลด CSV สำเร็จ"""
        # สร้างไฟล์ temporary
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            self.sample_data.to_csv(f.name, index=False)
            temp_file = f.name
        
        try:
            # ทดสอบการโหลด
            loaded_data = self.loader.load_csv(temp_file)
            
            self.assertFalse(loaded_data.empty)
            self.assertEqual(loaded_data.shape[1], self.sample_data.shape[1])
            
        finally:
            # ลบไฟล์ temporary
            os.unlink(temp_file)
    
    def test_load_csv_file_not_found(self):
        """ทดสอบการโหลด CSV เมื่อไฟล์ไม่พบ"""
        result = self.loader.load_csv('nonexistent_file.csv')
        self.assertTrue(result.empty)
    
    def test_clean_data(self):
        """ทดสอบการทำความสะอาดข้อมูล"""
        original_shape = self.sample_data.shape
        cleaned_data = self.loader.clean_data(self.sample_data)
        
        # ตรวจสอบว่าลบ duplicates แล้ว
        self.assertLess(cleaned_data.shape[0], original_shape[0])
        
        # ตรวจสอบว่าไม่มี missing values
        self.assertEqual(cleaned_data.isnull().sum().sum(), 0)
    
    def test_prepare_features(self):
        """ทดสอบการเตรียม features"""
        cleaned_data = self.loader.clean_data(self.sample_data)
        X, y = self.loader.prepare_features(cleaned_data, 'target')
        
        # ตรวจสอบ shape
        self.assertEqual(X.shape[0], y.shape[0])
        self.assertEqual(X.shape[1], cleaned_data.shape[1] - 1)  # ลบ target column
        
        # ตรวจสอบว่า X เป็น numpy array
        self.assertIsInstance(X, np.ndarray)
        self.assertIsInstance(y, np.ndarray)
    
    def test_prepare_features_invalid_target(self):
        """ทดสอบการเตรียม features เมื่อ target column ไม่พบ"""
        with self.assertRaises(ValueError):
            self.loader.prepare_features(self.sample_data, 'nonexistent_target')
    
    def test_split_data(self):
        """ทดสอบการแบ่งข้อมูล"""
        cleaned_data = self.loader.clean_data(self.sample_data)
        X, y = self.loader.prepare_features(cleaned_data, 'target')
        
        X_train, X_test, y_train, y_test = self.loader.split_data(X, y, test_size=0.2)
        
        # ตรวจสอบ shape
        total_samples = X.shape[0]
        expected_test_size = int(total_samples * 0.2)
        expected_train_size = total_samples - expected_test_size
        
        self.assertEqual(X_train.shape[0], expected_train_size)
        self.assertEqual(X_test.shape[0], expected_test_size)
        self.assertEqual(y_train.shape[0], expected_train_size)
        self.assertEqual(y_test.shape[0], expected_test_size)
        
        # ตรวจสอบว่า features มีจำนวนเท่ากัน
        self.assertEqual(X_train.shape[1], X_test.shape[1])


class TestLoadDataFunction(unittest.TestCase):
    """Test cases สำหรับ load_data function"""
    
    def setUp(self):
        """Setup สำหรับการทดสอบ"""
        # สร้างข้อมูลตัวอย่าง
        self.sample_data = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5],
            'feature2': [2, 4, 6, 8, 10],
            'target': [0, 1, 0, 1, 0]
        })
    
    def test_load_data_success(self):
        """ทดสอบ load_data function สำเร็จ"""
        # สร้างไฟล์ temporary
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            self.sample_data.to_csv(f.name, index=False)
            temp_file = f.name
        
        try:
            # ทดสอบการโหลด
            loaded_data = load_data(temp_file)
            
            self.assertFalse(loaded_data.empty)
            self.assertEqual(loaded_data.shape, self.sample_data.shape)
            
        finally:
            # ลบไฟล์ temporary
            os.unlink(temp_file)
    
    def test_load_data_file_not_found(self):
        """ทดสอบ load_data function เมื่อไฟล์ไม่พบ"""
        result = load_data('nonexistent_file.csv')
        self.assertTrue(result.empty)


class TestDataLoaderIntegration(unittest.TestCase):
    """Integration tests สำหรับ DataLoader"""
    
    def test_full_pipeline(self):
        """ทดสอบ pipeline ทั้งหมด"""
        # สร้างข้อมูลตัวอย่าง
        np.random.seed(42)
        data = pd.DataFrame({
            'feature1': np.random.normal(0, 1, 50),
            'feature2': np.random.normal(2, 1.5, 50),
            'feature3': np.random.choice(['A', 'B', 'C'], 50),
            'target': np.random.choice([0, 1], 50)
        })
        
        # เพิ่ม missing values และ duplicates
        data.loc[0:2, 'feature1'] = np.nan
        data = pd.concat([data, data.iloc[:2]], ignore_index=True)
        
        # รัน pipeline
        loader = DataLoader()
        
        # 1. ทำความสะอาดข้อมูล
        clean_data = loader.clean_data(data)
        
        # 2. เตรียม features
        X, y = loader.prepare_features(clean_data, 'target')
        
        # 3. แบ่งข้อมูล
        X_train, X_test, y_train, y_test = loader.split_data(X, y)
        
        # ตรวจสอบผลลัพธ์
        self.assertGreater(X_train.shape[0], 0)
        self.assertGreater(X_test.shape[0], 0)
        self.assertEqual(X_train.shape[0] + X_test.shape[0], X.shape[0])
        self.assertEqual(y_train.shape[0] + y_test.shape[0], y.shape[0])
        
        # ตรวจสอบว่าไม่มี missing values
        self.assertFalse(np.isnan(X_train).any())
        self.assertFalse(np.isnan(X_test).any())


if __name__ == '__main__':
    # รัน tests
    unittest.main(verbosity=2)