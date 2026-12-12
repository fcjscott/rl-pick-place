"""Report unfinished exercises as skipped ("E1 not done yet") instead of as failures.

Exercise gaps raise NotImplementedError("E<n>: ..."). Once you fill a gap, its tests run
for real and must pass.
"""

import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    exc = call.excinfo
    if exc is not None and exc.errisinstance(NotImplementedError) and \
            str(exc.value).startswith("E"):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1],
                           f"exercise not done yet: {exc.value}")
