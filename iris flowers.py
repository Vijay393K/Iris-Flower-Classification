import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier 
from sklearn.metrics import accuracy_score

iris=load_iris()
df=pd.DataFrame(iris.data,columns=iris.feature_names)
print(df.head())

df['flower_type']=iris.target
print(df.head())
print(iris.target_names)
df['flower_name']=df['flower_type'].map({0:'setosa',1:'versicolor',3:'virginica'})
print(df.head())

x=iris.data
y=iris.target

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=RandomForestClassifier()
model.fit(x_train,y_train)


y_pred=model.predict(x_test)
accuracy=accuracy_score(y_test,y_pred)

print(accuracy)

