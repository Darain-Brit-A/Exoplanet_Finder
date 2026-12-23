# 01_cover

Good morning. Our project is the Exoplanet Finder. We trained a convolutional neural network to tell real planet signals from false alarms. The yellow line is real data. It is the brightness of one Kepler star, and the dip in the middle is what we are looking for.

---

# 02_problem

NASA's Kepler telescope measured the brightness of a very large number of stars. We used 15,737 signals that NASA has already labelled. Only 3,600 of them, about 23 percent, are planet candidates. Most of the others are real dips with a different cause, usually two stars eclipsing each other. The rest are noise. Checking them all by hand takes a lot of work, so our task is to rank them and put the likely planets first.

---

# 03_transit

This is a real signal. Each grey dot is one brightness reading and the blue line is the typical value. When the planet crosses its star, the light drops by only 0.09 percent. The crossing takes about six hours, and it happens again every 97 days. The model learns to recognise this shape. We laid four dips on top of each other here, because one dip alone is hard to see in the noise.

---

# 04_data_split

We used two kinds of data. The first is the NASA catalogue: 15,737 signals with 21 measurements each, for our MLP. The second is 1,400 real light curves, half planet candidates and half false positives, for the CNNs. We split everything by star, 70 percent for training, 15 for validation and 15 for testing. If the same star were in both training and test, the model could recognise the star instead of the planet. No design and no cut-off was chosen on the test stars. To be exact, they were scored for each version of our project, so they are not completely fresh.

---

# 05_pipeline

This is how a light curve gets ready for the CNN. We download about a year of readings. We remove outliers and flatten the slow changes of the star itself. Then we fold the recording, so every orbit lies on top of the last one and the dips line up. Finally we summarise it as 201 values for the whole orbit and 61 values for a close-up of the dip. The CNN sees sequences of numbers, not images, so we use one-dimensional convolutions.

---

# 06_model

In the proposal we planned a simple CNN that sees only the whole orbit. We built it, and then we added a second one that also sees the close-up. Each view goes through its own convolution blocks. Each block has two convolution layers and a max-pooling layer. The two results are joined, pass through dense layers, and end in a sigmoid that gives a score from 0 to 1. The whole orbit can show a second dip, which often means two stars. The close-up shows the shape of the dip.

---

# 07_false_alarms

BLS, or Box Least Squares, is the classical method we promised to compare against. We use its signal strength at the known orbit. It raised 60 false alarms on the 210 test signals, and our dual-view CNN raised 16. But BLS is easy to beat here. It only says how strong a dip is, and Kepler had already found every one of these dips. So we also tested a simple model: logistic regression on 11 measurements of the dip. It raised 23 false alarms and found 96 of the 102 planet candidates. Our dual-view CNN found 94. So the fair comparison is 23 against 16, and with only 210 stars that difference could still be luck.

---

# 08_ranking

ROC-AUC measures how well a method ranks planets above false positives. 0.5 is guessing and 1 is perfect. The dual-view CNN reaches 0.952. The simple model reaches 0.926, so the CNN's lead is not certain with 210 stars. One number, the duration of the dip divided by the orbit, already reaches 0.846 without any training. That is because the planets here have longer orbits, about 10 days against 1 or 2 for the false positives, so their dips fill a smaller part of the orbit. The CNN from our proposal reaches 0.883, which is not clearly better than that one number. The second view is what helps. We trained both CNNs five times on the other stars, and the dual view was better by about 0.02. The lines show the uncertainty from the choice of test stars only.

---

# 09_catalogue

We also trained an MLP on NASA's ready-made measurements and compared it with classical models. Here deep learning does not win. The MLP and XGBoost both reach a ROC-AUC of 0.973. The MLP finds the most planets, with a recall of 0.96, but XGBoost and random forest are more precise. The CNN learns from the light curve, but it still needs three of these measurements: the orbit, the time and the duration of the dip. NASA's search supplied them.

---

# 10_final_model

We then asked what the CNN cannot see. Every dip is scaled to the same depth, so it does not know how deep the dip really is. We gave depth, orbit, a possible second dip and other measurements to boosted trees. The final model averages the trees and five CNNs. On 1,190 stars, each scored by a version that had not seen it, five CNNs reach 0.945, the trees 0.952 and both together 0.958. Both gains are small but clear in that test. On the 210 test stars the final model reaches 0.964 and finds 95 planets, but with 18 false alarms, two more than the single CNN. With so few stars we can't tell which of those two is better. But the final model clearly beats the simple model, 0.964 against 0.926, and the single CNN does not. The web app uses the final model.

---

# 11_limits

These dots show the dual-view CNN on the 210 test signals. We missed 8 planet candidates and wrongly flagged 16 false positives. Fifteen of those 16 are eclipsing stars or similar, which really do look like planets. There are three limits to remember. Half of this test set is planets, but in the full catalogue it is only 23 percent, so precision would be lower in practice. The test set is small. And a high score does not confirm a planet. It only tells us what to check first.

---

# 12_app

We built a web app so that anyone can try this. You can upload a light curve or type in the measurements of a signal. If you do not know the orbit, the app can search for the dip. It then scores the signal and shows what spoke for and against a planet. The search is not perfect, so the app warns you when a dip is weak. This screenshot shows our example star, where the search found the orbit by itself.

---

# 13_goals

In the proposal we promised three things. The first was a ranked list of candidates, and we ranked all 210 test signals. The second was fewer false alarms than the BLS baseline: 60 for BLS and 16 for our CNN. A simple model reaches 23, so part of that gain is easy to get. The third was evidence a person can check, and the web app shows it. Two things changed. We used only Kepler data, not TESS. And we added the close-up view, the MLP and the final model.

---

# 14_closing

To sum up, our dual-view CNN finds 94 of the 102 planet candidates with 16 false alarms. BLS signal strength gives 60, and a simple model gives 23. The CNN makes the first check, and people make the final one. Thank you. We are happy to take your questions.
