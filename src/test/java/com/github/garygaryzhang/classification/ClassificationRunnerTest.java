package com.github.garygaryzhang.classification;

import java.nio.file.Path;
import java.util.List;

import com.github.garygaryzhang.classification.ClassificationDemo.CliConfig;
import com.github.garygaryzhang.classification.ClassificationRunner.EvaluationResult;
import org.junit.jupiter.api.Test;
import weka.core.Instances;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ClassificationRunnerTest {

    private static final Path IRIS_PATH = Path.of("data/iris.arff");
    private static final Path WEATHER_PATH = Path.of("data/weather.nominal.arff");

    @Test
    void loadsIrisDatasetWithDefaultLastClassAttribute() throws Exception {
        Instances iris = ClassificationRunner.loadDataset(IRIS_PATH, -1);

        assertEquals(150, iris.numInstances());
        assertEquals(5, iris.numAttributes());
        assertEquals(3, iris.numClasses());
        assertEquals(4, iris.classIndex());
        assertEquals("class", iris.classAttribute().name());
    }

    @Test
    void loadsWeatherDatasetWithNominalAttributes() throws Exception {
        Instances weather = ClassificationRunner.loadDataset(WEATHER_PATH, -1);

        assertEquals(14, weather.numInstances());
        assertEquals(5, weather.numAttributes());
        assertEquals(2, weather.numClasses());
        assertEquals("play", weather.classAttribute().name());
    }

    @Test
    void rejectsMissingDatasetOrInvalidClassIndex() {
        assertThrows(IllegalArgumentException.class,
                () -> ClassificationRunner.loadDataset(Path.of("data/does-not-exist.arff"), -1));
        assertThrows(IllegalArgumentException.class,
                () -> ClassificationRunner.loadDataset(IRIS_PATH, 99));
    }

    @Test
    void evaluatesJ48AndNaiveBayesOnIris() throws Exception {
        Instances iris = ClassificationRunner.loadDataset(IRIS_PATH, -1);

        EvaluationResult j48 = ClassificationRunner.evaluateClassifier(
                ClassificationRunner.createJ48(""),
                "J48 (Decision Tree)",
                iris,
                10,
                42L);
        EvaluationResult nb = ClassificationRunner.evaluateClassifier(
                ClassificationRunner.createNaiveBayes(""),
                "Naive Bayes",
                iris,
                10,
                42L);

        assertEquals(150, j48.totalInstances());
        assertEquals(150, j48.correctInstances() + j48.incorrectInstances());
        assertTrue(j48.accuracyPercent() >= 90.0, "Expected J48 accuracy >= 90% on Iris, got " + j48.accuracyPercent());
        assertTrue(j48.weightedFMeasure() >= 0.90 && j48.weightedFMeasure() <= 1.0);
        assertTrue(j48.modelDescription().contains("J48"));

        assertEquals(150, nb.totalInstances());
        assertEquals(150, nb.correctInstances() + nb.incorrectInstances());
        assertTrue(nb.accuracyPercent() >= 90.0, "Expected NaiveBayes accuracy >= 90% on Iris, got " + nb.accuracyPercent());
        assertTrue(nb.weightedFMeasure() >= 0.90 && nb.weightedFMeasure() <= 1.0);
        assertTrue(nb.modelDescription().contains("Naive Bayes"));
    }

    @Test
    void evaluationIsDeterministicForSameSeed() throws Exception {
        Instances iris = ClassificationRunner.loadDataset(IRIS_PATH, -1);

        EvaluationResult first = ClassificationRunner.evaluateClassifier(
                ClassificationRunner.createJ48(""),
                "J48",
                iris,
                5,
                123L);
        EvaluationResult second = ClassificationRunner.evaluateClassifier(
                ClassificationRunner.createJ48(""),
                "J48",
                iris,
                5,
                123L);

        assertEquals(first.accuracyPercent(), second.accuracyPercent());
        assertEquals(first.kappa(), second.kappa());
        assertEquals(first.correctInstances(), second.correctInstances());
    }

    @Test
    void forwardsWekaClassifierOptions() throws Exception {
        Instances weather = ClassificationRunner.loadDataset(WEATHER_PATH, -1);

        EvaluationResult j48Unpruned = ClassificationRunner.evaluateClassifier(
                ClassificationRunner.createJ48("-U -M 1"),
                "J48",
                weather,
                5,
                42L);
        EvaluationResult nbKernel = ClassificationRunner.evaluateClassifier(
                ClassificationRunner.createNaiveBayes("-K"),
                "Naive Bayes",
                ClassificationRunner.loadDataset(IRIS_PATH, -1),
                5,
                42L);

        assertTrue(j48Unpruned.optionsSummary().contains("-U"));
        assertTrue(j48Unpruned.optionsSummary().contains("-M 1"));
        assertTrue(nbKernel.optionsSummary().contains("-K"));
    }

    @Test
    void formatsComparisonReportWithAndWithoutModels() throws Exception {
        Instances weather = ClassificationRunner.loadDataset(WEATHER_PATH, -1);
        EvaluationResult j48 = ClassificationRunner.evaluateClassifier(
                ClassificationRunner.createJ48(""),
                "J48 (Decision Tree)",
                weather,
                5,
                42L);

        String withModels = ClassificationRunner.formatComparisonReport(
                WEATHER_PATH, weather, 5, 42L, List.of(j48), true);
        String withoutModels = ClassificationRunner.formatComparisonReport(
                WEATHER_PATH, weather, 5, 42L, List.of(j48), false);

        assertTrue(withModels.contains("Confusion Matrix"));
        assertTrue(withModels.contains("Learned Model"));
        assertTrue(withoutModels.contains("Confusion Matrix"));
        assertFalse(withoutModels.contains("Learned Model"));
    }

    @Test
    void parsesCliDefaultsAndCustomFlags() {
        CliConfig defaults = ClassificationDemo.parseArgs(new String[]{});
        assertEquals(Path.of("data/iris.arff"), defaults.datasetPath());
        assertEquals(-1, defaults.classIndex());
        assertEquals(10, defaults.folds());
        assertEquals(42L, defaults.seed());
        assertTrue(defaults.showModels());
        assertFalse(defaults.showHelp());

        CliConfig custom = ClassificationDemo.parseArgs(new String[]{
                "--dataset", "data/weather.nominal.arff",
                "--class-index", "4",
                "--folds", "5",
                "--seed", "7",
                "--j48-opts", "-U -M 2",
                "--nb-opts", "-D",
                "--no-model"
        });
        assertEquals(Path.of("data/weather.nominal.arff"), custom.datasetPath());
        assertEquals(4, custom.classIndex());
        assertEquals(5, custom.folds());
        assertEquals(7L, custom.seed());
        assertEquals("-U -M 2", custom.j48Options());
        assertEquals("-D", custom.naiveBayesOptions());
        assertFalse(custom.showModels());

        assertTrue(ClassificationDemo.parseArgs(new String[]{"--help"}).showHelp());
    }

    @Test
    void rejectsInvalidCliArguments() {
        assertThrows(IllegalArgumentException.class,
                () -> ClassificationDemo.parseArgs(new String[]{"--unknown"}));
        assertThrows(IllegalArgumentException.class,
                () -> ClassificationDemo.parseArgs(new String[]{"--folds", "1"}));
        assertThrows(IllegalArgumentException.class,
                () -> ClassificationDemo.parseArgs(new String[]{"--dataset"}));
        assertThrows(IllegalArgumentException.class,
                () -> ClassificationDemo.parseArgs(new String[]{"--seed", "not-a-number"}));
    }
}
