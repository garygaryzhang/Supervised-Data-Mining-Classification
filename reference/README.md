# Reference Weka Source Files

This directory preserves the original two Java source files committed to this repository in July 2016:

| File | Weka Package / Class | Revision | Original License Header |
| --- | --- | --- | --- |
| `J48.java` | `weka.classifiers.trees.J48` | `11194` | GPL v3 or later (Copyright 1999–2012 University of Waikato) |
| `NaiveBayes.java` | `weka.classifiers.bayes.NaiveBayes` | `5928` | GPL v2 or later (Copyright 1999 University of Waikato) |

These files are kept here for **study and historical reference** only. They are not compiled directly because they belong to Weka's internal packages and depend on the rest of the Weka source tree.

The runnable demo in `src/main/java/` pulls Weka cleanly via Maven (`nz.ac.waikato.cms.weka:weka-stable`) so the project builds, runs, and passes tests without copying Weka internals.
