import pandas as pd
from random import shuffle,seed

df = pd.read_csv('dataset.csv')

index_array = list(df.index)

for i in range(4):
    seed()
    shuffle(index_array)

df_train = pd.DataFrame(df, index = index_array[0:round(0.8*len(index_array))])
df_train.to_csv("train.csv", index = False)
print('Train Done!')
df_val = pd.DataFrame(df, index = index_array[round(0.8*len(index_array))+1:round(0.9*len(index_array))])
df_val.to_csv("validation.csv", index = False)
print('Validation Done!')
df_tst = pd.DataFrame(df, index = index_array[round(0.9*len(index_array))+1:len(index_array)])
df_tst.to_csv("test.csv", index = False)
print('Test Done!')