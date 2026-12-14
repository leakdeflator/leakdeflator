# Where the script check and the labels disagree

99 notebooks. LeakDeflator names a leak at the "found" level where the label says none in 6 cases. Below are the lines each finding rests on. This is our own reading of our own tool's output; the blind sheet next to this file is for a second person.

### 2021-09-05-nb_1162 (preprocessing)

- **S6, line 25.** mean is computed on all rows, and the split comes after (line 168).

  ```python
  24: df["Self_Employed"]=df["Self_Employed"].fillna(stats.mode(df["Self_Employed"]))
  25: df["LoanAmount"]=df["LoanAmount"].fillna(np.mean(df["LoanAmount"]))
  26: df["Credit_History"]=df["Credit_History"].fillna(stats.mode(df["Credit_History"]))
  ```

- **S1, line 152.** power_transform is fitted on all rows, and the split comes after (line 168).

  ```python
  151: from sklearn.preprocessing import power_transform
  152: x=power_transform(x,method="yeo-johnson") #removing skewness
  153: import sklearn
  ```

- **S1, line 156.** MinMaxScaler is fitted on all rows, and the split comes after (line 168).

  ```python
  155: ms=MinMaxScaler()
  156: x=ms.fit_transform(x)
  157: x
  ```

### 2021-09-05-nb_2770 (preprocessing)

- **S6, line 48.** mean is computed on all rows, and the split comes after (line 89).

  ```python
  47: df.isnull().sum()
  48: df['Age']=df['Age'].fillna(df['Age'].mean())
  49: df['Embarked'].value_counts()
  ```

- **S6, line 50.** mode is computed on all rows, and the split comes after (line 89).

  ```python
  49: df['Embarked'].value_counts()
  50: df['Embarked']=df['Embarked'].fillna(df['Embarked'].mode()[0])
  51: df.isnull().sum()
  ```

- **S1, line 83.** power_transform is fitted on all rows, and the split comes after (line 89).

  ```python
  82: from sklearn.preprocessing import power_transform
  83: x=power_transform(x,method=('yeo-johnson'))
  84: x
  ```

- **S1, line 86.** StandardScaler is fitted on all rows, and the split comes after (line 89).

  ```python
  85: sc=StandardScaler()
  86: x=sc.fit_transform(x)
  87: x
  ```

### 2021-09-08-nb_1761 (multi)

- **S11, line 185.** The test rows are given to the model as validation_data, so they are scored after every round of training. With early stopping or a checkpoint on that score, they decide which model is kept.

  ```python
  184: checkpoint64 = callbacks.ModelCheckpoint(filepath64, monitor='val_accuracy', verbose=1, save_best_only=True, save_weights_only=False, mode='max')
  185: hist1 = basemodel1.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint1)
  186: hist4 = basemodel4.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint4)
  ```

- **S11, line 186.** The test rows are given to the model as validation_data, so they are scored after every round of training. With early stopping or a checkpoint on that score, they decide which model is kept.

  ```python
  185: hist1 = basemodel1.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint1)
  186: hist4 = basemodel4.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint4)
  187: hist16 = basemodel16.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint16)
  ```

- **S11, line 187.** The test rows are given to the model as validation_data, so they are scored after every round of training. With early stopping or a checkpoint on that score, they decide which model is kept.

  ```python
  186: hist4 = basemodel4.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint4)
  187: hist16 = basemodel16.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint16)
  188: hist32 = basemodel32.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint32)
  ```

- **S11, line 188.** The test rows are given to the model as validation_data, so they are scored after every round of training. With early stopping or a checkpoint on that score, they decide which model is kept.

  ```python
  187: hist16 = basemodel16.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint16)
  188: hist32 = basemodel32.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint32)
  189: hist64 = basemodel64.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint64)
  ```

- **S11, line 189.** The test rows are given to the model as validation_data, so they are scored after every round of training. With early stopping or a checkpoint on that score, they decide which model is kept.

  ```python
  188: hist32 = basemodel32.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint32)
  189: hist64 = basemodel64.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test) ,callbacks=checkpoint64)
  190: import matplotlib.pyplot as plt
  ```

### 2021-09-25-nb_2239 (multi)

- **S11, line 86.** The test rows are given to the model as validation_data, so they are scored after every round of training. With early stopping or a checkpoint on that score, they decide which model is kept.

  ```python
  85: 
  86: r = model.fit(
  87:     data_train,
  ```

### 2021-09-27-nb_1550 (multi)

- **S11, line 165.** A score of the test rows is compared in every round of a loop, so the round, model or setting that does best on the test rows is the one kept.

  ```python
  164:     # Save statistics.
  165:     if test_acc_1 > best_acc:
  166:         best_acc = test_acc_1
  ```

- **S11, line 220.** A score of the test rows is compared in every round of a loop, so the round, model or setting that does best on the test rows is the one kept.

  ```python
  219:     no_pretrain_results['test_acc@5'].append(test_acc_5)
  220:     if test_acc_1 > best_acc:
  221:         best_acc = test_acc_1
  ```

- **S11, line 265.** A score of the test rows is compared in every round of a loop, so the round, model or setting that does best on the test rows is the one kept.

  ```python
  264:     pretrain_results['test_acc@5'].append(test_acc_5)
  265:     if test_acc_1 > best_acc:
  266:         best_acc = test_acc_1
  ```

### 2021-09-30-nb_3336 (preprocessing)

- **S2, line 35.** corr selects features on all rows, and the split comes after (line 53).

  ```python
  34: #To measure its linearity
  35: df1=df.corr()
  36: df1
  ```

- **S3, line 55.** StandardScaler is fitted on the training rows, before the cross-validation on line 65, so each fold's test part had already been used.

  ```python
  54: Sca=StandardScaler()
  55: Sca.fit(X_train)
  56: X_train=Sca.transform(X_train)
  ```

