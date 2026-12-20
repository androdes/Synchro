"""Contract tests with deterministic completions. No checkpoint, shell or network."""
import asyncio
import json
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api_inference import ajouter_api_inference


class Moteur:
    def __init__(self):
        self.verrou = asyncio.Lock()
        self.output = '<tool_call>{"name":"search","arguments":{"q":"stage"}}</tool_call>'

    def resoudre(self, model):
        return ("local",)

    def flux(self, choix, prompt, arrets, **options):
        self.prompt = prompt
        yield {"prompt_tokens": 10}
        yield self.output[:6]
        yield self.output[6:]
        yield {"completion_tokens": 12, "raison": "stop"}


class TestOutils(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        self.m = Moteur()
        ajouter_api_inference(app, self.m)
        self.client = TestClient(app)
        self.msg = [{"role": "user", "content": "Find stage."}]
        self.tools = [{"type": "function", "function": {"name": "search", "parameters": {
            "type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"],
            "additionalProperties": False}}}]

    def chat(self, **kw):
        return self.client.post("/v1/chat/completions", json=dict(messages=self.msg, tools=self.tools) | kw)

    def test_roundtrip(self):
        choice = self.chat(tool_choice="required").json()["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        call = choice["message"]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"q":"stage"})
        self.msg.append(choice["message"])
        self.assertEqual(self.chat().status_code, 400)
        self.msg.append(dict(role="tool", tool_call_id=call["id"], content="Found at line 12"))
        self.m.output="Done"
        self.assertEqual(self.chat().json()["choices"][0]["message"]["content"], "Done")
        self.assertIn("Found at line 12", self.m.prompt)
        self.msg[-1]["tool_call_id"]="wrong"
        self.assertEqual(self.chat().status_code, 400)

    def test_sse(self):
        rep=self.chat(stream=True, stream_options={"include_usage":True})
        data=[json.loads(line[6:]) for line in rep.text.splitlines() if line.startswith("data: {")]
        self.assertEqual(data[1]["choices"][0]["delta"]["tool_calls"][0]["index"],0)
        self.assertEqual(data[2]["choices"][0]["finish_reason"],"tool_calls")
        self.assertEqual(data[-1]["usage"]["total_tokens"],22)
        self.assertTrue(rep.text.endswith("data: [DONE]\n\n"))

    def test_choice(self):
        self.assertEqual(self.chat(tool_choice={"type":"function","function":{"name":"missing"}}).status_code,400)
        self.assertNotIn("tool_calls",self.chat(tool_choice="none").json()["choices"][0]["message"])
        self.m.output="Hello"
        self.assertEqual(self.chat(tool_choice="required").status_code,422)
        self.assertEqual(self.chat(tools=[]).json()["choices"][0]["message"]["content"],"Hello")

    def test_invalid(self):
        for output in ('<tool_call>{', '<tool_call>{"name":"other","arguments":{}}</tool_call>',
                       '<tool_call>{"name":"search","arguments":{"q":12}}</tool_call>'):
            self.m.output=output
            self.assertEqual(self.chat(stream=True).status_code,422)
            self.assertFalse(self.m.verrou.locked())
        self.tools[0]["function"]["parameters"]={"$ref":"https://example.invalid/schema"}
        self.assertEqual(self.chat().status_code,400)
