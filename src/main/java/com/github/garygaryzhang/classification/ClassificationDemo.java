package com.github.garygaryzhang.classification;

import java.nio.file.Path;
import java.util.List;

import com.github.garygaryzhang.classification.ClassificationRunner.EvaluationResult;
import weka.core.Instances;

/**
 * Command-line demo comparing Weka's J48 (C4.5 Decision Tree) and Naive Bayes classifiers.
 */
public final class ClassificationDemo {

    public static final String DEFAULT_DATASET = "data/iris.arff";
    public static final int DEFAULT_FOLDS = 10;
    public static final long DEFAULT_SEED = 42L;

    private ClassificationDemo() {
    }

    /**
     * Parsed command-line configuration for {@link ClassificationDemo}.
     */
    public record CliConfig(
            Path datasetPath,
            int classIndex,
            int folds,
            long seed,
            String j48Options,
            String naiveBayesOptions,
            boolean showModels,
            boolean showHelp) {
    }

    public static void main(String[] args) {
        try {
            CliConfig config = parseArgs(args);
            if (config.showHelp()) {
                System.out.print(usageText());
                return;
            }

            Instances dataset = ClassificationRunner.loadDataset(config.datasetPath(), config.classIndex());
            int effectiveFolds = Math.min(config.folds(), dataset.numInstances());

            EvaluationResult j48Result = ClassificationRunner.evaluateClassifier(
                    ClassificationRunner.createJ48(config.j48Options()),
                    "J48 (Decision Tree)",
                    dataset,
                    effectiveFolds,
                    config.seed());

            EvaluationResult nbResult = ClassificationRunner.evaluateClassifier(
                    ClassificationRunner.createNaiveBayes(config.naiveBayesOptions()),
                    "Naive Bayes",
                    dataset,
                    effectiveFolds,
                    config.seed());

            System.out.print(ClassificationRunner.formatComparisonReport(
                    config.datasetPath(),
                    dataset,
                    effectiveFolds,
                    config.seed(),
                    List.of(j48Result, nbResult),
                    config.showModels()));
        } catch (IllegalArgumentException e) {
            System.err.println("Error: " + e.getMessage());
            System.err.println("Run with --help to see available options.");
            System.exit(1);
        } catch (Exception e) {
            System.err.println("Execution failed: " + e.getMessage());
            System.exit(1);
        }
    }

    /**
     * Parses CLI flags into an immutable {@link CliConfig}.
     *
     * @throws IllegalArgumentException if an unknown flag or invalid value is provided
     */
    public static CliConfig parseArgs(String[] args) {
        Path datasetPath = Path.of(DEFAULT_DATASET);
        int classIndex = -1;
        int folds = DEFAULT_FOLDS;
        long seed = DEFAULT_SEED;
        String j48Options = "";
        String naiveBayesOptions = "";
        boolean showModels = true;
        boolean showHelp = false;

        for (int i = 0; i < args.length; i++) {
            String arg = args[i];
            switch (arg) {
                case "-h", "--help" -> showHelp = true;
                case "--dataset" -> datasetPath = Path.of(requireValue(args, ++i, "--dataset"));
                case "--class-index" -> classIndex = parseInt(requireValue(args, ++i, "--class-index"), "--class-index");
                case "--folds" -> folds = parseInt(requireValue(args, ++i, "--folds"), "--folds");
                case "--seed" -> seed = parseLong(requireValue(args, ++i, "--seed"), "--seed");
                case "--j48-opts" -> j48Options = requireValue(args, ++i, "--j48-opts");
                case "--nb-opts" -> naiveBayesOptions = requireValue(args, ++i, "--nb-opts");
                case "--no-model" -> showModels = false;
                default -> throw new IllegalArgumentException("Unknown argument: " + arg);
            }
        }

        if (folds < 2) {
            throw new IllegalArgumentException("--folds must be at least 2 (got " + folds + ")");
        }

        return new CliConfig(datasetPath, classIndex, folds, seed, j48Options, naiveBayesOptions, showModels, showHelp);
    }

    private static String requireValue(String[] args, int index, String flag) {
        if (index >= args.length) {
            throw new IllegalArgumentException("Missing value for " + flag);
        }
        return args[index];
    }

    private static int parseInt(String value, String flag) {
        try {
            return Integer.parseInt(value);
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException("Invalid integer for " + flag + ": " + value);
        }
    }

    private static long parseLong(String value, String flag) {
        try {
            return Long.parseLong(value);
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException("Invalid integer for " + flag + ": " + value);
        }
    }

    public static String usageText() {
        return """
                Usage: ClassificationDemo [options]

                Compares Weka's J48 (C4.5 Decision Tree) and Naive Bayes classifiers
                using stratified k-fold cross-validation.

                Options:
                  --dataset <path>       Path to ARFF or CSV dataset (default: data/iris.arff)
                  --class-index <index>  0-based target attribute index (default: last attribute)
                  --folds <n>            Number of CV folds, >= 2 (default: 10)
                  --seed <n>             Random seed for shuffling (default: 42)
                  --j48-opts "<opts>"    Optional Weka flags passed to J48 (e.g. "-U -M 3")
                  --nb-opts "<opts>"     Optional Weka flags passed to NaiveBayes (e.g. "-K")
                  --no-model             Hide learned tree and probability distribution output
                  -h, --help             Show this help message
                """;
    }
}
