"""Assemble the nine-section Team 2 notebook with isolated dataset workflows."""
from pathlib import Path
import nbformat as nb

ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(text):cells.append(nb.v4.new_markdown_cell(text))
def code(text):cells.append(nb.v4.new_code_cell(text))

md('''# 1. Machine Learning in Cybersecurity
## Intrusion detection, phishing detection and cross-network transfer
**Team 2: Yabiel J Vazquez and Erick Reyes**

This project compares supervised classifiers, three neural architectures and normal-only anomaly detectors across UNSW-NB15, CIC-IDS2017 and PhiUSIIL. Within-dataset scores are high on CIC and phishing, but rare attacks remain difficult and the UNSW-to-CIC experiment shows poor transfer. Model selection uses training cross-validation; test scores characterize frozen choices. Feature screening, overlap checks and a byte-feature sensitivity show why benchmark accuracy alone is not evidence of deployment reliability. The final comparison, operational false-alarm scenario and limitations below support these conclusions.''')
md('''## 2. Imports, configuration and data loading
Run in the project environment from `environment.yml`. Put the official UNSW partitions in `data/raw/unsw/` and `MachineLearningCSV.zip` in `data/` or Downloads. PhiUSIIL is downloaded from UCI if absent. Source instructions and citations are in `data/README.md`.

This notebook performs fresh searches and fits. Outputs go to `results/final/` and `figures/final/`, preserving earlier checkpoints. Dataset-specific helper modules keep model and data state separate. The notebook, `src/`, dependencies and local inputs form one reproducible project.''')
code('''from pathlib import Path
import sys, json, platform, importlib.metadata, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'src/final_outputs.py').is_file())
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src import cic_workflow as cic, phishing_workflow as phishing
from src.unsw import load_data, audit, development_split, save_json, features
from src.eda import make_plots
from src.models import tune, evaluate, specifications
from src.multiclass import tune_multiclass, evaluate_multiclass
from src.unsupervised import train_unsupervised, evaluate_unsupervised
from src.regression import tune_regression, evaluate_regression
from src.final_outputs import eda_captions, comparison_table, unsw_interpretation, operational_table
from src.cross_dataset import VARIANTS, tune_source, prepare_cic, evaluate_frozen
FINAL=ROOT/'results/final'; FIGURES=ROOT/'figures/final'
FINAL.mkdir(parents=True,exist_ok=True);FIGURES.mkdir(parents=True,exist_ok=True)
environment={'python':platform.python_version(),'platform':platform.platform(),
    'packages':{name:importlib.metadata.version(name) for name in ['numpy','pandas','scikit-learn','imbalanced-learn','torch']}}
save_json(FINAL/'environment.json',environment)
display(environment)
started=time.perf_counter()
cic.initialize(); phishing.initialize()''')
code('''unsw_train,unsw_test,unsw_manifest=load_data(ROOT)
save_json(FINAL/'unsw/phase1/manifest.json',unsw_manifest)
save_json(FINAL/'unsw/phase1/quality_audit.json',audit(unsw_train,unsw_test))
display(pd.DataFrame(unsw_manifest))
display(pd.Series(audit(unsw_train,unsw_test)))
cic.load_clean();cic.split()
phishing.load_clean_split()''')
md('''## 3. Exploratory data analysis
Feature distributions use training rows. Full-file counts describe the input population; they do not select model settings. Each figure has an interpretation. Log-scaled counts and measurements expose imbalance and heavy tails.''')
md('### UNSW-NB15')
code('''unsw_dev,unsw_validation=development_split(unsw_train)
unsw_captions=make_plots(unsw_train.iloc[unsw_dev],FIGURES/'unsw/eda')
display(unsw_captions)''')
md('### CIC-IDS2017')
code('''captions=eda_captions(cic,phishing)
captions.to_csv(FINAL/'eda_interpretations.csv',index=False)
cic.run_eda()''')
md('### PhiUSIIL')
code('phishing.run_eda()')
md('''## 4. Preprocessing and validation
UNSW keeps the official 175,341/82,332 train/test partition. Identical predictor vectors stay together in grouped CV; official-test overlap is disclosed rather than silently removed. `id`, `label` and `attack_cat` are excluded from predictors. Numeric imputation/scaling and categorical encoding are fitted inside training folds.

CIC removes nonfinite rows, duplicate feature-label rows and conflicting labels before a category-stratified 70/15/15 split. Binary models use 30,000 training rows and a 100,000-row test sample. PhiUSIIL removes duplicate/conflicting URLs and predictor rows, drops URL/domain/title identifiers, uses an outer stratified 80/20 split and trains on 30,000 rows. Its 30,000-row validation sample is separate from the model-training sample. Phishing is recoded to positive class 1.

CIC uses signed-log compression, constant-feature removal and scaling. Phishing uses signed-log numeric scaling and fold-local TLD encoding. The same model-training rows and test rows are used for all classifiers within each dataset. Neither random within-CIC nor random within-PhiUSIIL splitting is a chronological deployment test.''')
code('''cic.preprocessing();phishing.preprocessing()
display(pd.DataFrame([
    {'dataset':'UNSW-NB15','train_rows':len(unsw_train),'test_rows':len(unsw_test),'CV':'5 grouped folds; SVM/k-NN train cap 10000'},
    {'dataset':'CIC-IDS2017','train_rows':len(cic.X_train),'test_rows':len(cic.X_test),'CV':'3 stratified folds'},
    {'dataset':'PhiUSIIL','train_rows':len(phishing.X_train),'test_rows':len(phishing.X_test),'CV':'3 stratified folds'}]))
print('Phishing test rows sharing an exact training domain:',int(phishing.domain_overlap.sum()))''')
md('''## 5. Unsupervised analysis
PCA fits training-only preprocessing and reports variance explained by 2, 10 and 20 components. Each K-Means detector fits eight clusters to normal training examples only, then flags distances above the 99th percentile of normal-training distances. No test label chooses this threshold.''')
md('### PCA and K-Means on UNSW-NB15')
code('''unsw_pca,unsw_anomaly_training=train_unsupervised(unsw_train,FINAL/'unsw/unsupervised')
unsw_anomaly=evaluate_unsupervised(unsw_test,FINAL/'unsw/unsupervised')
display(unsw_pca);display(pd.Series(unsw_anomaly))
display(Image(filename=str(FINAL/'unsw/unsupervised/pca_training_2d.png')))
display(Markdown('PCA is a variance summary, not a classification score. K-Means can have a low false-positive rate while missing most attacks; compare its recall with the supervised models.'))''')
md('### PCA and K-Means on CIC-IDS2017')
code('''cic.pca();cic.kmeans()
pd.Series({k:float(cic.pca.explained_variance_ratio_[:k].sum()) for k in [2,10,20]}).to_csv(FINAL/'cic/pca_variance.csv')'''.replace('cic.pca.explained','cic.pca_model.explained'))
# The original PCA cell binds pca; give the workflow method a distinct name.
cells[-1].source=cells[-1].source.replace('cic.pca();','cic.run_pca();')
md('### PCA and K-Means on PhiUSIIL')
code('phishing.run_pca();phishing.kmeans()')
md('''## 6. Supervised models
Training CV F1 chooses binary settings. Search grids are fixed; test scores do not choose winners. The five photo-required classifiers and three distinct neural architectures are applied to CIC and phishing. UNSW additionally retains Erick's k-NN, histogram gradient boosting, MLP and regression analyses.''')
models=[('Support Vector Machine','svm','An RBF margin classifier. CIC/phishing tune C over 1 and 10; UNSW tunes C over 0.1, 1 and 10 and gamma over scale and 0.01 on 10,000 stratified rows.'),
('Naive Bayes','naive_bayes','Gaussian feature likelihoods. CIC/phishing smoothing is 1e-9 or 1e-5; UNSW also searches 1e-7.'),
('Logistic Regression','logistic_regression','A regularized linear decision rule. CIC/phishing search C=0.1 or 1; UNSW searches 0.1, 1 or 10.'),
('Decision Tree','decision_tree','Feature-based rules with tuned depth. CIC/phishing search depth 10 or 20 with leaf size 3; UNSW also allows unlimited depth and searches leaf size 1 or 5.'),
('Random Forest','random_forest','An ensemble of 150 trees. CIC/phishing search leaf size 1 or 3 with balanced class weights; UNSW searches depth 20/unlimited and leaf size 1/3.')]
for title,name,description in models:
    md(f'### {title}\n{description}')
    code(f"display(tune(unsw_train,['{name}'],FINAL/'unsw/models/final',mode='final',folds=5,slow_cap=10000))\ncic.{name}();phishing.{name}()")
for title,name,desc in [('k-Nearest Neighbors','knn','UNSW: 10,000 stratified training rows, 5/15 neighbors and uniform/distance weighting.'),('Histogram Gradient Boosting','gradient_boosting','UNSW: 150 boosting iterations, learning rate 0.05/0.1, maximum leaves 15/31; internal early stopping disabled.'),('UNSW Multilayer Perceptron','mlp','UNSW: hidden layers (64) or (64,32), alpha 0.0001/0.01, maximum 500 iterations; training-only grouped CV.')]:
    md(f'### {title}\n{desc}')
    code(f"display(tune(unsw_train,['{name}'],FINAL/'unsw/models/final',mode='final',folds=5,slow_cap=10000))")
md('### Neural architecture definitions\nBoth datasets use 12 epochs, batches of 512, weighted binary cross-entropy, Adam and learning rates 0.001/0.0003. Every CV fold fits a fresh model and preprocessor.')
code('''cic.residual_block();cic.cnn_architecture();cic.neural_classifier()
phishing.residual_block();phishing.cnn_architecture();phishing.neural_classifier()''')
for title,name,desc in [('Deep MLP','deep_mlp','Dense hidden layers with 128, 64 and 32 units.'),('Deep Residual Network','deep_residual','Two residual blocks with 64-unit representations.'),('Deep 1D CNN','deep_cnn','Two convolutions over the ordered feature vector. Column adjacency is an architectural assumption, not a natural time sequence.')]:
    md(f'### {title}\n{desc}');code(f'cic.{name}();phishing.{name}()')
md('### Multiclass Random Forest and imbalance\nUNSW compares class weighting, capped undersampling and SMOTENC inside grouped folds. CIC compares weights, random undersampling and SMOTE inside stratified folds. Macro F1 selects the strategy; rare-class recall is reported separately.')
code("display(tune_multiclass(unsw_train,FINAL/'unsw/multiclass',mode='final'))\ncic.multiclass_data()")
for title,name in [('Class weights','class_weights'),('Undersampling','undersampling'),('SMOTE','smote')]:
    md(f'### CIC Random Forest - {title}');code(f'cic.{name}()')
md('### Normal-flow regression\nLinear, Ridge, Lasso and restricted degree-2 Polynomial regression predict log(1 + destination bytes) on normal UNSW training flows. Destination-derived predictors are excluded. Three grouped folds minimize log MAE; training-residual thresholds are explicitly an in-sample calibration limitation.')
code("display(tune_regression(unsw_train,FINAL/'unsw/regression',mode='final'))")
md('### Cross-dataset Random Forest\nBoth variants train on UNSW only. The primary uses duration in seconds, total packets and recomputed packet rate. The sensitivity adds approximate byte totals/rates; CIC payload bytes are not established as equivalent to UNSW byte counts. Both searches finish before the fixed CIC test sample is evaluated.')
code('''transfer_models={}
for variant,columns in VARIANTS.items():
    transfer_models[variant]=tune_source(unsw_train,columns,FINAL/'transfer'/variant)
    display(pd.DataFrame([transfer_models[variant][1]]))''')
md('''## 7. Model comparison and test evaluation
The table reports every binary model's parameters, CV mean/std, held-out metrics and measured cost. UNSW timing uses a median warm batch; CIC/phishing normalize one full-test prediction pass. These procedures and hardware differ, so timings are descriptive rather than a controlled speed contest.''')
code('''unsw_binary=evaluate(unsw_train,unsw_test,list(specifications()),FINAL/'unsw/models/final',FINAL/'unsw/test')
cic.run_comparison();phishing.run_comparison()
all_models=comparison_table(FINAL)
pd.set_option('display.max_columns',20)
display(all_models)''')
md('### ROC curves, confusion matrices and prediction cost')
code('''display(Image(filename=str(FINAL/'unsw/test/roc_curves.png')))
display(Image(filename=str(FINAL/'unsw/test/accuracy_vs_prediction_time.png')))
cic.roc();cic.confusions();cic.accuracy_time()
phishing.roc();phishing.confusions();phishing.accuracy_time()''')
md('### Multiclass performance and per-class recall')
code('''unsw_mc,unsw_per_class=evaluate_multiclass(unsw_train,unsw_test,FINAL/'unsw/multiclass',FINAL/'unsw/multiclass/test')
display(unsw_mc);display(unsw_per_class)
display(Image(filename=str(FINAL/'unsw/multiclass/test/class_weight_confusion_normalized.png')))
display(Image(filename=str(FINAL/'unsw/multiclass/test/per_class_recall.png')))
cic.multiclass_results();cic.class_recall();phishing.class_recall()''')
md('### Regression test results and neural training loss')
code('''regression_test=evaluate_regression(unsw_test,FINAL/'unsw/regression',FINAL/'unsw/regression/test')
display(regression_test)
cic.loss_curves();phishing.loss_curves()''')
md('### Cross-dataset performance drop')
code('''cic_transfer,cic_transfer_manifest=prepare_cic(ROOT)
save_json(FINAL/'transfer/cic_sample_manifest.json',cic_transfer_manifest)
transfer_rows=[];transfer_drops={}
for variant,(model,selection) in transfer_models.items():
    rows,delta=evaluate_frozen(model,selection,unsw_train,unsw_test,cic_transfer,ROOT,variant,
        output_base=FINAL/'transfer',figure_base=FIGURES/'transfer')
    transfer_rows.extend(rows);transfer_drops[variant]=delta
transfer=pd.DataFrame(transfer_rows);transfer.to_csv(FINAL/'transfer/comparison.csv',index=False)
save_json(FINAL/'transfer/performance_drops.json',transfer_drops)
display(transfer[['variant','dataset','precision','recall','f1','false_positive_rate','roc_auc','balanced_accuracy']])
display(pd.DataFrame(transfer_drops))
display(Image(filename=str(FIGURES/'transfer/packet_duration_primary_confusions.png')))
display(Image(filename=str(FIGURES/'transfer/packet_duration_primary_roc.png')))''')
md('''## 8. Interpretation, feature importance and project questions
Feature rankings describe fitted models, not causal relationships. UNSW permutation importance uses a separate grouped training holdout. CIC/phishing impurity rankings are calculated from training-fitted forests. Test scores do not choose the top ten features.''')
md('### UNSW importance and errors by attack category')
code('''unsw_winner,unsw_importance,unsw_errors=unsw_interpretation(unsw_train,unsw_test,FINAL,FIGURES/'interpretation')
display(unsw_importance.head(15));display(unsw_errors)
display(Image(filename=str(FIGURES/'interpretation/unsw_importance.png')))''')
md('### CIC and phishing feature analysis')
code('''cic.run_importance();cic.feature_subset();cic.single_feature();cic.error_analysis()
phishing.run_importance();phishing.feature_subset();phishing.single_feature();phishing.error_analysis()''')
md('''### Which models detect attacks with manageable false alarms?
The training-CV winner is the primary model for each dataset; a different model's higher observed test score does not change that selection. Low FPR on one benchmark does not establish an acceptable alert rate on another. The network rows assume 10 million flows per day and 0.1% attacks. The phishing row is a separate illustration with 10 million URL observations per day and 0.1% phishing; a URL is not a network flow. These are scenarios, not forecasts or universal security-operations thresholds.''')
code('''display(operational_table(all_models,FINAL))
print('For a budget of 1,000 false alerts/day over 9,990,000 benign flows: maximum FPR =',1000/9990000)
print('For zero observed false positives, a useful approximate 95% upper bound is 3 / number of tested benign rows, not zero risk.')''')
md('''### Which attacks are hardest and does rebalancing help?
UNSW Analysis and Backdoor and CIC web attacks are difficult in the recorded per-class results. Minority support is small and features overlap with other traffic. Rebalancing affects the training objective but cannot supply missing distinguishing information. Compare strategy selection by CV and per-class test results, not only overall accuracy. CIC Heartbleed, Infiltration and SQL-injection test support is one each; their measured recall is not a reliable population estimate.

### Why does performance fall across networks?
The transfer model loses full-dataset features and encounters different traffic, attacks, base rates and extraction rules. Bidirectional totals and microsecond-to-second conversion reduce specific mismatches but cannot align flow segmentation. Byte-based variants remain approximate. The same frozen model is compared on both tests; the within-CIC full-feature score is not its source baseline. The CIC holdout was used in earlier benchmark work, so the experiment is not newly blinded, although target outcomes do not tune these models.

### Which phishing features are reliable?
URLSimilarityIndex and webpage structure features rank highly in this dataset. Near-perfect single-feature validation is a reason to inspect feature construction and temporal/domain independence. The derived-score ablation and top-ten experiment are diagnostics, not proof that leakage is absent. Shared domains and dataset-specific collection artifacts remain possible explanations.

### How might an attacker evade detection and how can robustness improve?
An attacker could alter observable timing, packet sizes or website content while retaining a malicious objective. This project did not perform adversarial attack testing. Practical next steps are a common flow extractor, chronological and domain-grouped holdouts, constrained feature-perturbation tests, drift monitoring and validation-based alert thresholds. Combine model evidence with independent security signals and analyst review; do not deploy these benchmark decisions as automatic blocking rules.''')
md('''## 9. Conclusions and limitations
The project measures strong within-CIC and phishing discrimination, weaker UNSW rare-class detection, and poor cross-network transfer. Normal-only K-Means is not a substitute for supervised classification. The phishing benchmark requires particular caution because a derived similarity feature is highly predictive and exact domains can cross partitions.

The grids are small, the neural models have only 12 epochs, random seeds do not guarantee identical results across runtimes, and timing is hardware-dependent. UNSW official-test overlap is preserved and disclosed. Random CIC/phishing splits do not establish future performance. Regression thresholds use training residuals and may be optimistic. The cross-dataset tests mix network and extractor differences and do not identify their separate causal effects. All reported results are offline benchmark evidence.''')
code('''cic.run_summary();phishing.run_summary()
completion={'team':2,'members':['Yabiel J Vazquez','Erick Reyes'],
    'elapsed_seconds':time.perf_counter()-started,'binary_models':len(all_models),
    'unsw_training_rows':len(unsw_train),'unsw_test_rows':len(unsw_test),
    'cic_test_rows':len(cic.X_test),'phishing_test_rows':len(phishing.X_test),
    'transfer_rows':len(cic_transfer),'execution':'fresh searches and fits in this notebook run'}
save_json(FINAL/'completion.json',completion)
display(completion)''')
md('''### Contributions and references
Erick Reyes supplied the UNSW preparation, baseline classifiers, multiclass, unsupervised and regression work. Yabiel J Vazquez supplied the CIC and phishing work, repository integration and cross-dataset analysis. The final notebook and report integrate these contributions.

1. UNSW Canberra, [UNSW-NB15 dataset and original publications](https://research.unsw.edu.au/projects/unsw-nb15-dataset).
2. Canadian Institute for Cybersecurity, [CIC-IDS2017 dataset](https://www.unb.ca/cic/datasets/ids-2017.html).
3. A. Prasad and S. Chandra, [PhiUSIIL](https://doi.org/10.1016/j.cose.2023.103545), Computers & Security, 2024; [UCI dataset 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset).
4. M. Ring et al., [A Survey of Network-based Intrusion Detection Data Sets](https://arxiv.org/abs/1903.02460), Computers & Security, 2019.
5. D. Arp et al., [Dos and Don'ts of Machine Learning in Computer Security](https://www.usenix.org/conference/usenixsecurity22/presentation/arp), USENIX Security, 2022.
6. F. Pendlebury et al., [TESSERACT](https://www.usenix.org/conference/usenixsecurity19/presentation/pendlebury), USENIX Security, 2019.

The written report contains the full bibliography and discussion. The source feature-mapping evidence is recorded in `docs/CROSS_DATASET_PROTOCOL.md`.''')
n=nb.v4.new_notebook(cells=cells)
n.metadata['kernelspec']={'display_name':'Python 3 (ipykernel)','language':'python','name':'python3'}
nb.write(n,ROOT/'notebooks/Project2_Team2.ipynb')
print('Created final notebook with',len(cells),'cells.')
