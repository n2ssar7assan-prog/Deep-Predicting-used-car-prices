# Contributors

## Team

| # | Name | GitHub |
|---|---|---|
| 1 | Hassan Ahmed Nassar | [@n2ssar7assan-prog](https://github.com/n2ssar7assan-prog) |
| 2 | Muhammad Ehab | [@muhamad-ehab](https://github.com/muhamad-ehab) |
| 3 | — | [@mohamedabdellatif2120](https://github.com/mohamedabdellatif2120) |
| 4 | — | [@omarnader347-sudo](https://github.com/omarnader347-sudo) |
| 5 | — | [@yousidhagag2006-bit](https://github.com/yousidhagag2006-bit) |
| 6 | — | [@mustafazayed10](https://github.com/mustafazayed10) |
| 7 | — | [@eidmostafa866-hash](https://github.com/eidmostafa866-hash) |
| 8 | — | [@youssefhelal66-tech](https://github.com/youssefhelal66-tech) |

Members whose GitHub profile carries no display name are listed by handle.

## How the work was divided

The project was carried by eight workstreams, one per member:

1. **Team lead, data collection and splitting.** Collecting the listings and photographs, cleaning the table, and the split by `listing_id` so no car appears in both training and test.
2. **Preprocessing and augmentation.** The cleaning rules, the transform pairs, and the augmentation applied only during training.
3. **Price model.** `CarPriceNet` in both arms: the metadata-only baseline and the image extension.
4. **Brand classifier.** EfficientNet-B0 with ImageNet transfer learning, 18 classes, head replaced with 1280 to 18.
5. **Hyperparameter tuning and regularization.** Every setting in the two trainers, and the record of how the runs actually behaved.
6. **Evaluation and error analysis.** Car-level accuracy, macro F1, the per-brand metrics and the confusion matrix, and which of the model's errors matter.
7. **Inference pipeline and interface.** The FastAPI service, the four endpoints, and the page that drives them.
8. **Report and repository.** The technical report, the documentation, and the repository itself.

## Ground rules this project was held to

- Every number in the documentation is read from the code, the results files or the checkpoints. Nothing is estimated.
- The test split is touched once, by the checkpoint already selected on validation.
- What could not be reproduced is stated as such rather than presented as complete: the price model's training table and the image dataset are not in this repository. See README section 12.2.
