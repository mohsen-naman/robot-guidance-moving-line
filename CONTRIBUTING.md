# Contributing

Thanks for your interest. This is a simulation study; contributions that fix bugs, improve tests or clarify the
docs are welcome.

1. **Open an issue first** to describe the bug or the change, so we can agree on the approach before you write code.
2. **Set up:** `make setup` (creates `.venv` and installs the package with its dev, crosscheck and cpp extras).
   Use `make setup-locked` for the exact versions in `requirements-lock.txt`.
3. **Test before a pull request:** `make test` must pass (C++ build, C++ unit tests, all Python tests except
   `wallclock`). If you change timing or real-time code, also run `make test-realtime` on an idle machine.
   If you change results, run `make reproduce` and explain any changed numbers.
4. **Conventions:**
   - SI units (m, rad, s) everywhere; convert to mm/deg only at brand boundaries.
   - Quaternions are (w, x, y, z), Hamilton convention. SciPy uses (x, y, z, w): reorder only in the one tested
     conversion function.
   - `T_a_b` is the pose of frame b in frame a, so `p_a = T_a_b @ p_b`; every pose has named frames.
   - New code comes with tests; keep functions small and readable.
5. **Simulation only:** do not claim results on real robots or real controllers. The brand adapters are
   simplified "-like" mocks, not vendor software.

By contributing you agree that your contribution is licensed under the MIT license (see `LICENSE`) and that you
follow the [Code of Conduct](CODE_OF_CONDUCT.md).
