# Releasing

DOLFINx-MPC X.Y is for DOLFINx X.Y. Its version is managed with [bump-my-version](https://callowayproject.github.io/bump-my-version/), configured in [.bumpversion.toml](.bumpversion.toml) and installed with the `dev` dependencies.
Between releases the version is a development version, `X.Y.Z.devN`; a release drops the suffix.
Run the bumps from the root of the repository. Each bump makes a commit but no tag, so start from a clean working tree. `bump-my-version show-bump` previews what each bump gives.

1. When DOLFINx X.Y is released, run `bump-my-version bump release` (`0.12.0.dev1 -> 0.12.0`) on a branch and open a pull request. Besides the version, this sets the DOLFINx version of the docker image, adds the release to the documentation, updates the citation, and moves the changes under `main` in the changelog to the release. The pull request also builds the documentation and the docker image. Merge it once everything passes.
2. Tag the merged commit on `main`. Pushing the tag publishes the docker image, and starts a run of "Build and deploy docs" on `main` that publishes the documentation:

   ```bash
   git switch main && git pull
   git tag v0.12.0
   git push origin v0.12.0
   ```

3. In a new pull request, start the next version with `bump-my-version bump minor` (`0.12.0 -> 0.13.0.dev0`). This also moves the required DOLFINx to 0.13.

For a patch release, use `bump patch` (`0.12.0 -> 0.12.1.dev0`) in step 3, and then start again from step 1. For a beta release, use `bump pre_n` (`0.12.0.dev0 -> 0.12.0.dev1`) in step 1 and tag it as `v0.12.0.dev1`; it isn't added to the documentation.

## Which DOLFINx is used

The CMake package of DOLFINx only accepts requests for its own minor version, so the CI builds against the newest release of DOLFINx X.Y, or `main` if it isn't released yet. DOLFINx `main` moves to the next minor version soon after a release, so DOLFINx-MPC isn't tested against it again until step 3.
