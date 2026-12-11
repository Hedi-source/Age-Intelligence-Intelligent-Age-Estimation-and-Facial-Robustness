# Optional research paths, relative to the extracted project root.
# Copy to datasets.local.ps1 and dot-source it from the project root.
# Pass these values to research scripts' --images-root / --dataset-root flags.
$AgeLensAgeDB = (Resolve-Path '.\datasets\AgeDB\images').Path
$AgeLensAppaReal = (Resolve-Path '.\datasets\appa-real-release\appa-real-release').Path
# UTKFace is not included in this local transfer.
