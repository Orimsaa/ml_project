"""
Machine Learning Model Module
สำหรับการสร้าง ฝึก และประเมินผลโมเดล ML
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import os
from typing import Dict, Any, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns


class MLModel:
    """Base class สำหรับ Machine Learning Models"""
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize ML Model
        
        Args:
            model_type (str): ประเภทของโมเดล ('random_forest', 'logistic', 'svm', 'gradient_boosting')
        """
        self.model_type = model_type
        self.model = self._create_model()
        self.is_trained = False
        self.feature_names = None
        
    def _create_model(self):
        """สร้างโมเดลตามประเภทที่เลือก"""
        models = {
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                max_depth=10,
                min_samples_split=5
            ),
            'logistic': LogisticRegression(
                random_state=42,
                max_iter=1000
            ),
            'svm': SVC(
                random_state=42,
                probability=True
            ),
            'gradient_boosting': GradientBoostingClassifier(
                random_state=42,
                n_estimators=100,
                learning_rate=0.1
            )
        }
        
        if self.model_type not in models:
            raise ValueError(f"ไม่รองรับโมเดลประเภท: {self.model_type}")
            
        return models[self.model_type]
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              feature_names: Optional[list] = None) -> Dict[str, float]:
        """
        ฝึกโมเดล
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training targets
            feature_names (list): ชื่อของ features (optional)
            
        Returns:
            Dict[str, float]: ผลการฝึกโมเดล
        """
        print(f"กำลังฝึกโมเดล {self.model_type}...")
        
        # เก็บชื่อ features
        if feature_names:
            self.feature_names = feature_names
        else:
            self.feature_names = [f'feature_{i}' for i in range(X_train.shape[1])]
        
        # ฝึกโมเดล
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # ประเมินผลบน training set
        train_pred = self.model.predict(X_train)
        train_accuracy = accuracy_score(y_train, train_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5)
        
        results = {
            'train_accuracy': train_accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        print(f"Training Accuracy: {train_accuracy:.4f}")
        print(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return results
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        ทำนายผล
        
        Args:
            X_test (np.ndarray): Test features
            
        Returns:
            np.ndarray: Predictions
        """
        if not self.is_trained:
            raise ValueError("โมเดลยังไม่ได้ฝึก กรุณาเรียก train() ก่อน")
            
        return self.model.predict(X_test)
    
    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """
        ทำนายความน่าจะเป็น
        
        Args:
            X_test (np.ndarray): Test features
            
        Returns:
            np.ndarray: Prediction probabilities
        """
        if not self.is_trained:
            raise ValueError("โมเดลยังไม่ได้ฝึก กรุณาเรียก train() ก่อน")
            
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_test)
        else:
            raise ValueError("โมเดลนี้ไม่รองรับการทำนายความน่าจะเป็น")
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        ประเมินผลโมเดล
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test targets
            
        Returns:
            Dict[str, Any]: ผลการประเมิน
        """
        if not self.is_trained:
            raise ValueError("โมเดลยังไม่ได้ฝึก กรุณาเรียก train() ก่อน")
        
        # ทำนายผล
        y_pred = self.predict(X_test)
        
        # คำนวณ metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        results = {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred
        }
        
        print(f"Test Accuracy: {accuracy:.4f}")
        print("\\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return results
    
    def plot_confusion_matrix(self, y_test: np.ndarray, y_pred: np.ndarray, 
                            class_names: Optional[list] = None):
        """
        แสดง Confusion Matrix
        
        Args:
            y_test (np.ndarray): True labels
            y_pred (np.ndarray): Predicted labels
            class_names (list): ชื่อของ classes (optional)
        """
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names or range(len(np.unique(y_test))),
                   yticklabels=class_names or range(len(np.unique(y_test))))
        plt.title(f'Confusion Matrix - {self.model_type}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.show()
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        ดู Feature Importance (สำหรับโมเดลที่รองรับ)
        
        Returns:
            pd.DataFrame: Feature importance
        """
        if not self.is_trained:
            raise ValueError("โมเดลยังไม่ได้ฝึก กรุณาเรียก train() ก่อน")
        
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            return importance_df
        else:
            print("โมเดลนี้ไม่รองรับ feature importance")
            return pd.DataFrame()
    
    def plot_feature_importance(self, top_n: int = 10):
        """
        แสดงกราฟ Feature Importance
        
        Args:
            top_n (int): จำนวน features ที่ต้องการแสดง
        """
        importance_df = self.get_feature_importance()
        
        if not importance_df.empty:
            plt.figure(figsize=(10, 6))
            top_features = importance_df.head(top_n)
            
            sns.barplot(data=top_features, x='importance', y='feature')
            plt.title(f'Top {top_n} Feature Importance - {self.model_type}')
            plt.xlabel('Importance')
            plt.tight_layout()
            plt.show()
    
    def hyperparameter_tuning(self, X_train: np.ndarray, y_train: np.ndarray, 
                            param_grid: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        ปรับ Hyperparameters
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training targets
            param_grid (Dict): Parameter grid สำหรับ GridSearch
            
        Returns:
            Dict[str, Any]: ผลการปรับ parameters
        """
        if param_grid is None:
            # Default parameter grids
            default_grids = {
                'random_forest': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, None],
                    'min_samples_split': [2, 5, 10]
                },
                'logistic': {
                    'C': [0.1, 1, 10],
                    'solver': ['liblinear', 'lbfgs']
                },
                'svm': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear']
                },
                'gradient_boosting': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                }
            }
            param_grid = default_grids.get(self.model_type, {})
        
        print(f"กำลังปรับ hyperparameters สำหรับ {self.model_type}...")
        
        # GridSearchCV
        grid_search = GridSearchCV(
            self.model, param_grid, cv=5, 
            scoring='accuracy', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # อัพเดทโมเดลด้วย best parameters
        self.model = grid_search.best_estimator_
        self.is_trained = True
        
        results = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return results
    
    def save_model(self, filepath: str):
        """
        บันทึกโมเดล
        
        Args:
            filepath (str): path สำหรับบันทึกโมเดล
        """
        if not self.is_trained:
            raise ValueError("โมเดลยังไม่ได้ฝึก ไม่สามารถบันทึกได้")
        
        # สร้าง directory ถ้าไม่มี
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # บันทึกโมเดลและข้อมูลเพิ่มเติม
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, filepath)
        print(f"บันทึกโมเดลแล้วที่: {filepath}")
    
    def load_model(self, filepath: str):
        """
        โหลดโมเดล
        
        Args:
            filepath (str): path ของโมเดลที่ต้องการโหลด
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"ไม่พบไฟล์โมเดล: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.model_type = model_data['model_type']
        self.feature_names = model_data['feature_names']
        self.is_trained = model_data['is_trained']
        
        print(f"โหลดโมเดลแล้วจาก: {filepath}")


class ModelComparison:
    """Class สำหรับเปรียบเทียบโมเดลหลายตัว"""
    
    def __init__(self, model_types: list = None):
        """
        Initialize Model Comparison
        
        Args:
            model_types (list): รายการประเภทโมเดลที่ต้องการเปรียบเทียบ
        """
        if model_types is None:
            model_types = ['random_forest', 'logistic', 'svm', 'gradient_boosting']
        
        self.model_types = model_types
        self.models = {}
        self.results = {}
    
    def compare_models(self, X_train: np.ndarray, y_train: np.ndarray,
                      X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
        """
        เปรียบเทียบโมเดลหลายตัว
        
        Args:
            X_train, y_train: Training data
            X_test, y_test: Test data
            
        Returns:
            pd.DataFrame: ผลการเปรียบเทียบ
        """
        comparison_results = []
        
        for model_type in self.model_types:
            print(f"\\n=== ทดสอบโมเดล: {model_type} ===")
            
            # สร้างและฝึกโมเดล
            model = MLModel(model_type)
            train_results = model.train(X_train, y_train)
            
            # ประเมินผล
            test_results = model.evaluate(X_test, y_test)
            
            # เก็บผลลัพธ์
            self.models[model_type] = model
            self.results[model_type] = {
                'train_accuracy': train_results['train_accuracy'],
                'cv_mean': train_results['cv_mean'],
                'cv_std': train_results['cv_std'],
                'test_accuracy': test_results['accuracy']
            }
            
            comparison_results.append({
                'model': model_type,
                'train_accuracy': train_results['train_accuracy'],
                'cv_score': train_results['cv_mean'],
                'cv_std': train_results['cv_std'],
                'test_accuracy': test_results['accuracy']
            })
        
        # สร้าง DataFrame สำหรับเปรียบเทียบ
        comparison_df = pd.DataFrame(comparison_results)
        comparison_df = comparison_df.sort_values('test_accuracy', ascending=False)
        
        print("\\n=== ผลการเปรียบเทียบโมเดล ===")
        print(comparison_df.to_string(index=False))
        
        return comparison_df
    
    def get_best_model(self) -> MLModel:
        """
        เลือกโมเดลที่ดีที่สุด
        
        Returns:
            MLModel: โมเดลที่มี test accuracy สูงสุด
        """
        if not self.results:
            raise ValueError("ยังไม่ได้เปรียบเทียบโมเดล กรุณาเรียก compare_models() ก่อน")
        
        best_model_type = max(self.results.keys(), 
                            key=lambda x: self.results[x]['test_accuracy'])
        
        print(f"โมเดลที่ดีที่สุด: {best_model_type}")
        print(f"Test Accuracy: {self.results[best_model_type]['test_accuracy']:.4f}")
        
        return self.models[best_model_type]


# ตัวอย่างการใช้งาน
if __name__ == "__main__":
    from sklearn.datasets import make_classification
    
    print("=== ตัวอย่างการใช้งาน MLModel ===")
    
    # สร้างข้อมูลตัวอย่าง
    X, y = make_classification(n_samples=1000, n_features=10, n_classes=2, random_state=42)
    
    # แบ่งข้อมูล
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # ทดสอบโมเดลเดี่ยว
    print("\\n--- ทดสอบ Random Forest ---")
    model = MLModel('random_forest')
    model.train(X_train, y_train)
    results = model.evaluate(X_test, y_test)
    
    # ทดสอบการเปรียบเทียบโมเดล
    print("\\n--- เปรียบเทียบโมเดลหลายตัว ---")
    comparison = ModelComparison(['random_forest', 'logistic'])
    comparison_df = comparison.compare_models(X_train, y_train, X_test, y_test)
    best_model = comparison.get_best_model()
    
    print("\\n=== เสร็จสิ้นการทดสอบ ===")