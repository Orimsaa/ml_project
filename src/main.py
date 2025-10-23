"""
Main Script สำหรับ ML Project
Entry point สำหรับการรันโครงงาน Machine Learning
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# เพิ่ม src path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import DataLoader, load_data
from model import MLModel, ModelComparison


def create_sample_data():
    """สร้างข้อมูลตัวอย่างสำหรับทดสอบ"""
    print("=== สร้างข้อมูลตัวอย่าง ===")
    
    # สร้างข้อมูลจำลอง
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        n_classes=2,
        random_state=42
    )
    
    # สร้าง feature names
    feature_names = [f'feature_{i+1}' for i in range(X.shape[1])]
    
    # สร้าง DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    # เพิ่ม categorical feature
    df['category'] = np.random.choice(['A', 'B', 'C'], size=len(df))
    
    # เพิ่ม missing values บางส่วน
    missing_indices = np.random.choice(df.index, size=50, replace=False)
    df.loc[missing_indices, 'feature_1'] = np.nan
    
    missing_indices = np.random.choice(df.index, size=30, replace=False)
    df.loc[missing_indices, 'category'] = np.nan
    
    # บันทึกข้อมูล
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    data_path = os.path.join(data_dir, 'sample_data.csv')
    df.to_csv(data_path, index=False)
    
    print(f"บันทึกข้อมูลตัวอย่างแล้วที่: {data_path}")
    print(f"ข้อมูล: {df.shape[0]} rows, {df.shape[1]} columns")
    
    return data_path


def run_basic_pipeline():
    """รัน ML Pipeline พื้นฐาน"""
    print("\\n=== เริ่มต้น ML Pipeline ===")
    
    # สร้างข้อมูลตัวอย่าง
    data_path = create_sample_data()
    
    # โหลดและเตรียมข้อมูล
    print("\\n--- การโหลดและเตรียมข้อมูล ---")
    loader = DataLoader()
    data = loader.load_csv(data_path)
    
    # แสดงข้อมูลพื้นฐาน
    loader.basic_info(data)
    
    # ทำความสะอาดข้อมูล
    clean_data = loader.clean_data(data)
    
    # เตรียม features และ target
    X, y = loader.prepare_features(clean_data, 'target')
    
    # แบ่งข้อมูล
    X_train, X_test, y_train, y_test = loader.split_data(X, y)
    
    # ฝึกโมเดลเดี่ยว
    print("\\n--- การฝึกโมเดล Random Forest ---")
    model = MLModel('random_forest')
    train_results = model.train(X_train, y_train)
    
    # ประเมินผล
    test_results = model.evaluate(X_test, y_test)
    
    # แสดง Feature Importance
    importance_df = model.get_feature_importance()
    if not importance_df.empty:
        print("\\nTop 5 Important Features:")
        print(importance_df.head().to_string(index=False))
    
    # บันทึกโมเดล
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'random_forest_model.pkl')
    model.save_model(model_path)
    
    return model, test_results


def run_model_comparison():
    """เปรียบเทียบโมเดลหลายตัว"""
    print("\\n=== การเปรียบเทียบโมเดล ===")
    
    # โหลดข้อมูล
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'sample_data.csv')
    
    if not os.path.exists(data_path):
        print("ไม่พบข้อมูล กำลังสร้างข้อมูลใหม่...")
        data_path = create_sample_data()
    
    loader = DataLoader()
    data = loader.load_csv(data_path)
    clean_data = loader.clean_data(data)
    X, y = loader.prepare_features(clean_data, 'target')
    X_train, X_test, y_train, y_test = loader.split_data(X, y)
    
    # เปรียบเทียบโมเดล
    comparison = ModelComparison(['random_forest', 'logistic', 'gradient_boosting'])
    comparison_df = comparison.compare_models(X_train, y_train, X_test, y_test)
    
    # เลือกโมเดลที่ดีที่สุด
    best_model = comparison.get_best_model()
    
    # บันทึกโมเดลที่ดีที่สุด
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    os.makedirs(model_dir, exist_ok=True)
    best_model_path = os.path.join(model_dir, 'best_model.pkl')
    best_model.save_model(best_model_path)
    
    return comparison_df, best_model


def run_hyperparameter_tuning():
    """ปรับ Hyperparameters"""
    print("\\n=== การปรับ Hyperparameters ===")
    
    # โหลดข้อมูล
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'sample_data.csv')
    
    if not os.path.exists(data_path):
        data_path = create_sample_data()
    
    loader = DataLoader()
    data = loader.load_csv(data_path)
    clean_data = loader.clean_data(data)
    X, y = loader.prepare_features(clean_data, 'target')
    X_train, X_test, y_train, y_test = loader.split_data(X, y)
    
    # ปรับ hyperparameters สำหรับ Random Forest
    model = MLModel('random_forest')
    
    # กำหนด parameter grid
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [5, 10],
        'min_samples_split': [2, 5]
    }
    
    tuning_results = model.hyperparameter_tuning(X_train, y_train, param_grid)
    
    # ประเมินผลโมเดลที่ปรับแล้ว
    test_results = model.evaluate(X_test, y_test)
    
    # บันทึกโมเดลที่ปรับแล้ว
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    tuned_model_path = os.path.join(model_dir, 'tuned_random_forest.pkl')
    model.save_model(tuned_model_path)
    
    return tuning_results, test_results


def demonstrate_model_loading():
    """แสดงการโหลดโมเดลที่บันทึกไว้"""
    print("\\n=== การโหลดโมเดลที่บันทึกไว้ ===")
    
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'best_model.pkl')
    
    if os.path.exists(model_path):
        # โหลดโมเดล
        loaded_model = MLModel()
        loaded_model.load_model(model_path)
        
        # ทดสอบการทำนาย
        data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'sample_data.csv')
        if os.path.exists(data_path):
            loader = DataLoader()
            data = loader.load_csv(data_path)
            clean_data = loader.clean_data(data)
            X, y = loader.prepare_features(clean_data, 'target')
            X_train, X_test, y_train, y_test = loader.split_data(X, y)
            
            # ทำนายด้วยโมเดลที่โหลด
            predictions = loaded_model.predict(X_test[:5])
            print(f"ตัวอย่างการทำนาย: {predictions}")
            
            # ประเมินผล
            results = loaded_model.evaluate(X_test, y_test)
            print(f"Accuracy ของโมเดลที่โหลด: {results['accuracy']:.4f}")
        else:
            print("ไม่พบข้อมูลสำหรับทดสอบ")
    else:
        print("ไม่พบโมเดลที่บันทึกไว้")


def main():
    """Main function"""
    print("🤖 ยินดีต้อนรับสู่ ML Project!")
    print("=" * 50)
    
    try:
        # 1. รัน Basic Pipeline
        model, results = run_basic_pipeline()
        
        # 2. เปรียบเทียบโมเดล
        comparison_df, best_model = run_model_comparison()
        
        # 3. ปรับ Hyperparameters
        tuning_results, tuned_results = run_hyperparameter_tuning()
        
        # 4. แสดงการโหลดโมเดล
        demonstrate_model_loading()
        
        print("\\n" + "=" * 50)
        print("🎉 เสร็จสิ้นการรัน ML Pipeline!")
        print("\\n📊 สรุปผลลัพธ์:")
        print(f"- โมเดลพื้นฐาน (Random Forest): {results['accuracy']:.4f}")
        print(f"- โมเดลที่ดีที่สุดจากการเปรียบเทียบ: {comparison_df.iloc[0]['test_accuracy']:.4f}")
        print(f"- โมเดลหลังปรับ Hyperparameters: {tuned_results['accuracy']:.4f}")
        
        print("\\n📁 ไฟล์ที่สร้าง:")
        print("- data/sample_data.csv")
        print("- models/random_forest_model.pkl")
        print("- models/best_model.pkl")
        print("- models/tuned_random_forest.pkl")
        
    except Exception as e:
        print(f"❌ เกิดข้อผิดพลาด: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()