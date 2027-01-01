import json
from icbps_pipeline import db as m


def test_forecast_persistence_and_legacy_cache():
    make=m.make_session_factory("sqlite://")
    video="sample"
    result={"steps":[{"timeS":0,"count":3}]}
    with make() as db:
        m.save_analysis(db, video, "test", result)
        forecast={"horizonsS":[3,5,10],"rows":[{"timeS":8}]}
        result["forecast"]=forecast
        assert not m.save_analysis(db,video,"test",result,True)
        assert json.loads(db.get(m.BehaviourForecast,video).payload)==forecast
        m.save_analysis(db,video,"test",dict(result,forecast=None))
        assert db.get(m.BehaviourForecast,video) is None
        m.save_analysis(db,video,"test",result)
        m.delete_video_rows(db,video,"test")
        db.commit()
        assert db.get(m.BehaviourForecast,video) is None

