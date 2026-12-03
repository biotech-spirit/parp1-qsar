# Чеклист публикации на GitHub

Порядок действий для выпуска репозитория в открытый доступ.

## 1. Предварительная проверка

- [ ] `git status` чист, всё нужное закоммичено
- [ ] В корне есть: `README.md`, `LICENSE`, `CITATION.cff`, `DATA.md`,
      `CONTRIBUTING.md`, `requirements.txt`, `.gitignore`
- [ ] `requirements.txt` — минимальный (только реально нужные пакеты),
      без платформенно-специфичных зависимостей вроде `pywinpty`
- [ ] `git ls-files` не содержит `__pycache__`, `*.pyc`, `_local_only/`,
      `_github_prep/`, `data/`
- [ ] Тесты проходят локально: `pytest tests/ -v`

## 2. Создание репозитория на GitHub

- [ ] Создать пустой репозиторий (без README/LICENSE — они уже есть)
- [ ] Подключить remote:
  ```bash
  git remote add origin git@github.com:<user>/parp1-qsar.git
  ```
- [ ] Отправить код:
  ```bash
  git push -u origin main
  ```

## 3. Настройка GitHub

- [ ] Вкладка **Actions**: убедиться, что workflow CI запустился на push
      и прошёл зелёным (бейдж в README можно добавить позже)
- [ ] **Settings → General**: проверить описание и темы (topics):
      `qsar`, `parp1`, `chembl`, `machine-learning`, `rdkit`
- [ ] Проверить, что GitHub подхватил `LICENSE` (показывается в шапке)

## 4. Релиз v1.0.0

- [ ] **Releases → Draft a new release**
- [ ] Tag: `v1.0.0`, target: `main`
- [ ] Title: `v1.0.0 — QSAR model for PARP1 inhibitors`
- [ ] Notes (на английском, черновик):

  > QSAR model of PARP1 inhibitors built on ChEMBL 37 data
  > (target CHEMBL3105, 3457 molecules). RandomForest on ECFP4
  > fingerprints; strict scaffold+publication split gives
  > ROC-AUC 0.862 (classification) and RMSE 0.913 pIC50 (regression).
  > Includes full reproducible pipeline, evaluation protocols,
  > figures and summary tables.

- [ ] Publish release
