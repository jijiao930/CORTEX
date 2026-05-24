"""
CORTEX API 测试

测试 FastAPI 端点
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestHealthEndpoint:
    """健康检查测试"""

    def test_health_returns_200(self):
        """健康检查应返回 200"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_contains_service_name(self):
        """应包含服务名"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        data = client.get("/health").json()
        assert data["service"] == "CORTEX"

    def test_health_contains_version(self):
        """应包含版本号"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        data = client.get("/health").json()
        assert "version" in data


class TestAnalyzeEndpoint:
    """分析端点测试"""

    def test_analyze_missing_file(self):
        """文件不存在应返回 404"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.post("/api/v1/analyze", json={
            "document_path": "/nonexistent/file.pdf"
        })
        assert response.status_code == 404

    def test_analyze_valid_request(self):
        """有效请求应返回 200"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        # 创建临时文件
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w") as f:
            f.write("测试文档内容")
            temp_path = f.name

        try:
            response = client.post("/api/v1/analyze", json={
                "document_path": temp_path
            })
            assert response.status_code == 200
            assert "pipeline_id" in response.json()
        finally:
            os.unlink(temp_path)


class TestStatusEndpoint:
    """状态端点测试"""

    def test_status_no_pipeline(self):
        """无流水线时返回空列表"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.get("/api/v1/status")
        assert response.status_code == 200

    def test_status_nonexistent_pipeline(self):
        """不存在的流水线返回 404"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.get("/api/v1/status?pipeline_id=nonexistent")
        assert response.status_code == 404


class TestDocumentsEndpoint:
    """文档端点测试"""

    def test_list_documents(self):
        """文档列表"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.get("/api/v1/documents")
        assert response.status_code == 200
        assert "documents" in response.json()


class TestInsightsEndpoint:
    """洞察端点测试"""

    def test_list_insights(self):
        """洞察列表"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.get("/api/v1/insights")
        assert response.status_code == 200
        assert "insights" in response.json()


class TestAgentsEndpoint:
    """Agent 端点测试"""

    def test_list_agents(self):
        """Agent 列表"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.get("/api/v1/agents")
        assert response.status_code == 200
        assert "agents" in response.json()


class TestMetricsEndpoint:
    """指标端点测试"""

    def test_metrics(self):
        """系统指标"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.get("/api/v1/metrics")
        assert response.status_code == 200


class TestQAEndpoint:
    """问答端点测试"""

    def test_qa_no_pipeline(self):
        """无流水线时问答应返回 400"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.post("/api/v1/qa", json={
            "question": "测试问题"
        })
        assert response.status_code == 400


class TestKnowledgeEndpoint:
    """知识图谱端点测试"""

    def test_knowledge_query_empty(self):
        """空图谱查询"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.get("/api/v1/knowledge/query?entity=测试")
        assert response.status_code == 200

    def test_export_graph_empty(self):
        """空图谱导出"""
        from api.server import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        response = client.get("/api/v1/knowledge/graph")
        assert response.status_code == 404


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
