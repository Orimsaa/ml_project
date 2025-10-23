"""
Data Loading และ Preprocessing Module
สำหรับการโหลดและเตรียมข้อมูลสำหรับ Machine Learning
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os
from typing import Tuple, Optional


class DataLoader:
    """Class สำหรับการโหลดและประมวลผลข้อมูล"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_csv(self, file_path: str) -> pd.DataFrame:
        """
        โหลดข้อมูลจากไฟล์ CSV
        
        Args:
            file_path (str): path ของไฟล์ CSV
            
        Returns:
            pd.DataFrame: ข้อมูลที่โหลดมา
        """
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"ไม่พบไฟล์: {file_path}")
                
            data = pd.read_csv(file_path)
            print(f"โหลดข้อมูลสำเร็จ: {data.shape[0]} rows, {data.shape[1]} columns")
            return data
            
        except Exception as e:
            print(f"เกิดข้อผิดพลาดในการโหลดข้อมูล: {e}")
            return pd.DataFrame()
    
    def basic_info(self, data: pd.DataFrame) -> None:
        """
        แสดงข้อมูลพื้นฐานของ dataset
        
        Args:
            data (pd.DataFrame): ข้อมูลที่ต้องการดูข้อมูล
        """
        print("=== ข้อมูลพื้นฐาน ===")
        print(f"Shape: {data.shape}")
        print(f"Columns: {list(data.columns)}")
        print(f"Data types:\n{data.dtypes}")
        print(f"Missing values:\n{data.isnull().sum()}")
        print(f"Duplicated rows: {data.duplicated().sum()}")
        
    def clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        ทำความสะอาดข้อมูลพื้นฐาน
        
        Args:
            data (pd.DataFrame): ข้อมูลที่ต้องการทำความสะอาด
            
        Returns:
            pd.DataFrame: ข้อมูลที่ทำความสะอาดแล้ว
        """
        cleaned_data = data.copy()
        
        # ลบ duplicate rows
        initial_rows = len(cleaned_data)
        cleaned_data = cleaned_data.drop_duplicates()
        removed_duplicates = initial_rows - len(cleaned_data)
        
        if removed_duplicates > 0:
            print(f"ลบ duplicate rows: {removed_duplicates} rows")
        
        # จัดการ missing values (ตัวอย่างเบื้องต้น)
        numeric_columns = cleaned_data.select_dtypes(include=[np.number]).columns
        categorical_columns = cleaned_data.select_dtypes(include=['object']).columns
        
        # Fill missing values สำหรับ numeric columns ด้วย median
        for col in numeric_columns:
            if cleaned_data[col].isnull().sum() > 0:
                median_val = cleaned_data[col].median()
                cleaned_data[col].fillna(median_val, inplace=True)
                print(f"Fill missing values ใน {col} ด้วย median: {median_val}")
        
        # Fill missing values สำหรับ categorical columns ด้วย mode
        for col in categorical_columns:
            if cleaned_data[col].isnull().sum() > 0:
                mode_val = cleaned_data[col].mode()[0] if not cleaned_data[col].mode().empty else 'Unknown'
                cleaned_data[col].fillna(mode_val, inplace=True)
                print(f"Fill missing values ใน {col} ด้วย mode: {mode_val}")
        
        return cleaned_data
    
    def prepare_features(self, data: pd.DataFrame, target_column: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        เตรียม features และ target สำหรับการฝึกโมเดล
        
        Args:
            data (pd.DataFrame): ข้อมูลที่เตรียมแล้ว
            target_column (str): ชื่อ column ของ target
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: X (features), y (target)
        """
        if target_column not in data.columns:
            raise ValueError(f"ไม่พบ target column: {target_column}")
        
        # แยก features และ target
        X = data.drop(columns=[target_column])
        y = data[target_column]
        
        # จัดการ categorical features
        categorical_columns = X.select_dtypes(include=['object']).columns
        
        for col in categorical_columns:
            # Simple label encoding (ในการใช้งานจริงอาจใช้ One-Hot Encoding)
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            print(f"Encoded categorical column: {col}")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Encode target if it's categorical
        if y.dtype == 'object':
            y_encoded = self.label_encoder.fit_transform(y)
            print(f"Encoded target column: {target_column}")
            return X_scaled, y_encoded
        
        return X_scaled, y.values
    
    def split_data(self, X: np.ndarray, y: np.ndarray, 
                   test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        แบ่งข้อมูลเป็น train และ test sets
        
        Args:
            X (np.ndarray): Features
            y (np.ndarray): Target
            test_size (float): สัดส่วนของ test set
            random_state (int): Random seed
            
        Returns:
            Tuple: X_train, X_test, y_train, y_test
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Train set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        return X_train, X_test, y_train, y_test


def load_data(file_path: str, target_column: str = None) -> pd.DataFrame:
    """
    Convenience function สำหรับการโหลดข้อมูลอย่างง่าย
    
    Args:
        file_path (str): path ของไฟล์ข้อมูล
        target_column (str): ชื่อ target column (optional)
        
    Returns:
        pd.DataFrame: ข้อมูลที่โหลดมา
    """
    loader = DataLoader()
    data = loader.load_csv(file_path)
    
    if not data.empty:
        loader.basic_info(data)
        data = loader.clean_data(data)
    
    return data


# ตัวอย่างการใช้งาน
if __name__ == "__main__":
    # ตัวอย่างการสร้างข้อมูลจำลอง
    np.random.seed(42)
    
    # สร้างข้อมูลตัวอย่าง
    n_samples = 1000
    data = {
        'feature1': np.random.normal(0, 1, n_samples),
        'feature2': np.random.normal(2, 1.5, n_samples),
        'feature3': np.random.choice(['A', 'B', 'C'], n_samples),
        'target': np.random.choice([0, 1], n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # เพิ่ม missing values บางส่วน
    df.loc[np.random.choice(df.index, 50), 'feature1'] = np.nan
    df.loc[np.random.choice(df.index, 30), 'feature3'] = np.nan
    
    print("=== ตัวอย่างการใช้งาน DataLoader ===")
    
    # ใช้งาน DataLoader
    loader = DataLoader()
    loader.basic_info(df)
    
    # ทำความสะอาดข้อมูล
    clean_df = loader.clean_data(df)
    
    # เตรียม features
    X, y = loader.prepare_features(clean_df, 'target')
    
    # แบ่งข้อมูล
    X_train, X_test, y_train, y_test = loader.split_data(X, y)
    
    print("=== เสร็จสิ้นการเตรียมข้อมูล ===")