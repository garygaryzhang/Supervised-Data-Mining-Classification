package com.github.garygaryzhang.classification;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.Random;

import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.trees.J48;
import weka.core.Instances;
import weka.core.OptionHandler;
import weka.core.Utils;
import weka.core.converters.ConverterUtils.DataSource;

/**
 * Loads ARFF/CSV datasets via Weka and evaluates supervised classifiers
 * (J48 C4.5 decision tree and Naive Bayes) using stratified cross-validation.
 */
public final class ClassificationRunner {

    private ClassificationRunner() {
    }

    /**
     * Summary of a single classifier's trained model and cross-validation metrics.
     */
    public record EvaluationResult(
            String classifierName,
            String optionsSummary,
            String modelDescription,
            Evaluation evaluation,
            int totalInstances,
            int correctInstances,
            int incorrectInstances,
            double accuracyPercent,
            double kappa,
            double weightedPrecision,
            double weightedRecall,
            double weightedFMeasure) {
    }

    /**
     * Loads a dataset from disk and assigns the target class attribute.
     *
     * @param datasetPath path to an ARFF or CSV dataset file
     * @param classIndex  0-based index of the class attribute, or {@code -1} for the last attribute
     * @return loaded Weka {@link Instances} with class index set
     * @throws Exception if the file is missing, empty, unreadable, or {@code classIndex} is out of range
     */
    public static Instances loadDataset(Path datasetPath, int classIndex) throws Exception {
        if (!Files.isRegularFile(datasetPath)) {
            throw new IllegalArgumentException("Dataset file not found: " + datasetPath);
        }

        DataSource source = new DataSource(datasetPath.toString());
        Instances data = source.getDataSet();
        if (data == null || data.numInstances() == 0) {
            throw new IllegalArgumentException("Dataset contains no instances: " + datasetPath);
        }

        int resolvedClassIndex = classIndex < 0 ? data.numAttributes() - 1 : classIndex;
        if (resolvedClassIndex < 0 || resolvedClassIndex >= data.numAttributes()) {
            throw new IllegalArgumentException(
                    String.format("Class index %d is out of range for dataset with %d attributes",
                            resolvedClassIndex, data.numAttributes()));
        }

        data.setClassIndex(resolvedClassIndex);
        return data;
    }

    /**
     * Creates a configured {@link J48} decision tree classifier.
     */
    public static J48 createJ48(String optionString) throws Exception {
        J48 classifier = new J48();
        applyOptions(classifier, optionString);
        return classifier;
    }

    /**
     * Creates a configured {@link NaiveBayes} classifier.
     */
    public static NaiveBayes createNaiveBayes(String optionString) throws Exception {
        NaiveBayes classifier = new NaiveBayes();
        applyOptions(classifier, optionString);
        return classifier;
    }

    private static void applyOptions(OptionHandler handler, String optionString) throws Exception {
        if (optionString != null && !optionString.isBlank()) {
            String[] options = Utils.splitOptions(optionString);
            handler.setOptions(options);
        }
    }

    /**
     * Fits the classifier on the full dataset (for inspecting the learned model)
     * and evaluates it via deterministic stratified k-fold cross-validation.
     *
     * @param classifier configured Weka classifier instance
     * @param name       display name for reporting
     * @param dataset    training/evaluation dataset with class index set
     * @param folds      number of cross-validation folds (must be between 2 and {@code dataset.numInstances()})
     * @param seed       random seed for fold shuffling
     * @return structured evaluation metrics and trained model description
     */
    public static EvaluationResult evaluateClassifier(
            Classifier classifier,
            String name,
            Instances dataset,
            int folds,
            long seed) throws Exception {

        if (dataset.classIndex() < 0) {
            throw new IllegalArgumentException("Dataset class index must be set before evaluation");
        }
        if (folds < 2 || folds > dataset.numInstances()) {
            throw new IllegalArgumentException(
                    String.format("Folds must be between 2 and %d (got %d)", dataset.numInstances(), folds));
        }

        Instances evalData = new Instances(dataset);
        Classifier modelCopy = AbstractClassifier.makeCopy(classifier);
        modelCopy.buildClassifier(new Instances(dataset));

        Evaluation evaluation = new Evaluation(evalData);
        evaluation.crossValidateModel(
                AbstractClassifier.makeCopy(classifier),
                evalData,
                folds,
                new Random(seed));

        String optionsSummary = "";
        if (classifier instanceof OptionHandler optionHandler) {
            optionsSummary = Utils.joinOptions(optionHandler.getOptions());
        }

        int total = (int) Math.round(evaluation.numInstances());
        int correct = (int) Math.round(evaluation.correct());
        int incorrect = (int) Math.round(evaluation.incorrect());

        return new EvaluationResult(
                name,
                optionsSummary.isBlank() ? "(defaults)" : optionsSummary,
                modelCopy.toString().stripTrailing(),
                evaluation,
                total,
                correct,
                incorrect,
                evaluation.pctCorrect(),
                evaluation.kappa(),
                safeMetric(evaluation.weightedPrecision()),
                safeMetric(evaluation.weightedRecall()),
                safeMetric(evaluation.weightedFMeasure()));
    }

    private static double safeMetric(double value) {
        return Double.isNaN(value) ? 0.0 : value;
    }

    /**
     * Renders a readable comparison report for stdout.
     */
    public static String formatComparisonReport(
            Path datasetPath,
            Instances dataset,
            int folds,
            long seed,
            List<EvaluationResult> results,
            boolean showModels) throws Exception {

        StringBuilder out = new StringBuilder();
        out.append("========================================================================\n");
        out.append("Supervised Data Mining Classification Comparison\n");
        out.append("========================================================================\n");
        out.append(String.format("Dataset        : %s (%s)%n", datasetPath, dataset.relationName()));
        out.append(String.format("Instances      : %d%n", dataset.numInstances()));
        out.append(String.format("Attributes     : %d (class: %s, %d classes)%n",
                dataset.numAttributes(),
                dataset.classAttribute().name(),
                dataset.numClasses()));
        out.append(String.format("Validation     : %d-fold stratified cross-validation (seed=%d)%n", folds, seed));
        out.append("\n");

        out.append(String.format(Locale.US,
                "%-22s %10s %8s %10s %10s %10s  %s%n",
                "Classifier", "Accuracy", "Kappa", "Precision", "Recall", "F1", "Correct/Total"));
        out.append("------------------------------------------------------------------------\n");

        for (EvaluationResult r : results) {
            out.append(String.format(Locale.US,
                    "%-22s %9.2f%% %8.4f %10.4f %10.4f %10.4f  %d/%d%n",
                    r.classifierName(),
                    r.accuracyPercent(),
                    r.kappa(),
                    r.weightedPrecision(),
                    r.weightedRecall(),
                    r.weightedFMeasure(),
                    r.correctInstances(),
                    r.totalInstances()));
        }

        for (EvaluationResult r : results) {
            out.append("\n------------------------------------------------------------------------\n");
            out.append(String.format("%s  [options: %s]%n", r.classifierName(), r.optionsSummary()));
            out.append("------------------------------------------------------------------------\n");
            out.append(r.evaluation().toMatrixString("Confusion Matrix")).append("\n");
            if (showModels) {
                out.append("Learned Model (trained on full dataset):\n");
                out.append(r.modelDescription()).append("\n");
            }
        }

        return out.toString();
    }
}
