.PHONY: test bench audit reproduce

test:
	pytest -v --cov=depcache_mcp --cov-report=term-missing tests/unit/ tests/integration/

bench:
	PYTHONPATH=. python3 -m bench.runner_replay

audit:
	pytest -v tests/audit_results.py

reproduce: test bench audit
