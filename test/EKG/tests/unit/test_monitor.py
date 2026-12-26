from eskg.utils.monitor import ResourceMonitor


def test_monitor_without_spark_reports_memory():
    monitor = ResourceMonitor(None, interval=0.01)
    monitor.start()
    stats = monitor.stop()
    assert stats["psutil_available"] is True
    assert stats["peak_rss_mb"] >= stats["rss_start_mb"]
