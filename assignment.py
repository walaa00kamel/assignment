# -*- coding: utf-8 -*-

# استيراد المكتبات
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics.pairwise import cosine_similarity
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import numpy as np

# =============================
# 1) إنشاء بيانات بسيطة
# =============================

# جدول الطلاب
students = pd.DataFrame({
    "student_id": [1, 2, 3, 4, 5],
    "age": [15, 16, 15, 17, 16],
    "study_hours": [5, 3, 4, 6, 2],
    "grade": [80, 70, 75, 90, 60]  # درجة الرياضيات
})

print("جدول الطلاب:")
print(students, "\n")

# جدول الأنشطة
activities = pd.DataFrame({
    "student_id": [1, 2, 3, 4, 5],
    "activities": [
        ["Football", "Music"],
        ["Music", "Chess"],
        ["Football", "Chess"],
        ["Music", "Football"],
        ["Chess"]
    ]
})

print("جدول الأنشطة:")
print(activities, "\n")

# جدول الدرجات
grades = pd.DataFrame({
    "student_id": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
    "subject": ["Math", "Science", "English"] * 5,
    "score": [80, 85, 78, 70, 75, 72, 75, 70, 68, 90, 88, 85, 60, 65, 63]
})

print("جدول الدرجات:")
print(grades, "\n")

# =============================
# 2) Regression: Linear Regression
# =============================
X = students[["age", "study_hours"]]  # المتغيرات المستقلة
y = students["grade"]                 # المتغير التابع

model = LinearRegression()
model.fit(X, y)

# اختبار التنبؤ
pred = model.predict([[16, 5]])  # طالب عمره 16 ويدرس 5 ساعات
print("التنبؤ بدرجة الرياضيات لطالب (age=16, study_hours=5):", pred[0], "\n")

# =============================
# 3) Association: Apriori
# =============================

te = TransactionEncoder()
te_ary = te.fit(activities["activities"]).transform(activities["activities"])
df_activities = pd.DataFrame(te_ary, columns=te.columns_)

# تطبيق apriori
frequent_itemsets = apriori(df_activities, min_support=0.3, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)

print("قواعد الارتباط بين الأنشطة:")
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]], "\n")

# =============================
# 4) Similarity: Cosine Similarity
# =============================

pivot = grades.pivot(index="student_id", columns="subject", values="score").fillna(0)

similarity_matrix = cosine_similarity(pivot)
similarity_df = pd.DataFrame(similarity_matrix, index=pivot.index, columns=pivot.index)

print("مصفوفة التشابه بين الطلاب (Cosine Similarity):")
print(similarity_df, "\n")

# تحديد الطالبين الأكثر تشابهاً
similarity_df_values = similarity_df.where(~np.eye(similarity_df.shape[0], dtype=bool))
max_sim = similarity_df_values.max().max()
pair = similarity_df_values.stack().idxmax()

print(f"أكثر طالبين متشابهين: {pair} بدرجة تشابه = {max_sim:.2f}")
