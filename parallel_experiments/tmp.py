import porepy as pp


class MyModel(pp.SinglePhaseFlow):
    pass


model_params = {
    "grid_type": "simplex",
}
model = MyModel(params=model_params)
model.prepare_simulation()

runner_params = {"prepare_simulation": False}
runner = pp.ModelRunner(model=model, params=runner_params)
status = runner.run()
assert status.is_success()
