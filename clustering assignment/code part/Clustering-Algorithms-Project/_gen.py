import numpy as np, pandas as pd
np.random.seed(42)
pts, lbl = [], []
n=80
pts.append(np.column_stack([np.random.normal(-6,.8,n), np.random.normal(-6,.8,n)])); lbl+=[0]*n
pts.append(np.column_stack([np.random.normal(6,.8,n), np.random.normal(6,.8,n)])); lbl+=[1]*n
pts.append(np.column_stack([np.random.normal(-6,.8,n), np.random.normal(6,.8,n)])); lbl+=[2]*n
n=60; th=np.linspace(0,np.pi,n)
pts.append(np.column_stack([np.cos(th)*3+np.random.normal(0,.15,n), np.sin(th)*3+np.random.normal(0,.15,n)])); lbl+=[3]*n
pts.append(np.column_stack([np.cos(th)*3+1.5+np.random.normal(0,.15,n), -np.sin(th)*3-.5+np.random.normal(0,.15,n)])); lbl+=[4]*n
th2=np.random.uniform(0,2*np.pi,n); r=4.5+np.random.normal(0,.2,n)
pts.append(np.column_stack([r*np.cos(th2)+6, r*np.sin(th2)-6])); lbl+=[5]*n
n2=20
pts.append(np.column_stack([np.random.uniform(-10,12,n2), np.random.uniform(-12,10,n2)])); lbl+=[-1]*n2
A=np.vstack(pts); L=np.array(lbl)
idx=np.random.permutation(len(L)); A,L=A[idx],L[idx]
df=pd.DataFrame({'x':np.round(A[:,0],4),'y':np.round(A[:,1],4),'true_label':L})
out=r'c:\Users\bruk3\Downloads\Telegram Desktop\seya chis\seya chis\Clustering-Algorithms-Project\datasets\clustering_dataset.csv'
df.to_csv(out,index=False)
print('Saved',len(df),'rows')
print(df.true_label.value_counts().sort_index())
