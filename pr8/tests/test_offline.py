import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx
import openai
from openai.types.chat import ChatCompletion

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import assistant, llm, tools
from shop import service


def tc(name, args, call_id="c1"):
    raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}


def msg(content=None, calls=None):
    out = {"role": "assistant"}
    if content is not None:
        out["content"] = content
    if calls:
        out["tool_calls"] = calls
    return out


def reply(message, finish="stop"):
    return {"message": message, "finish_reason": finish, "model": "fake",
            "elapsed": 0.01,
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, messages, tools_specs, tool_choice="auto"):
        self.requests.append({"messages": [dict(m) for m in messages],
                              "tool_choice": tool_choice,
                              "tools": len(tools_specs)})
        if not self.replies:
            raise AssertionError("скрипт моделі вичерпано")
        return self.replies.pop(0)


class Base(unittest.TestCase):
    def setUp(self):
        service.reset()
        env = mock.patch.dict(os.environ, {"SHOP_FAILURE_RATE": "0", "SHOP_DELAY_MS": "0"})
        env.start()
        self.addCleanup(env.stop)

    def ask(self, customer, replies, rounds=3):
        scripted = ScriptedLLM(replies)
        with mock.patch.object(llm, "chat", side_effect=scripted), \
                mock.patch.object(assistant, "MAX_ROUNDS", rounds):
            result = assistant.answer("питання", customer)
        return result, scripted


class ToolLayerTests(Base):
    def test_order_number_normalized_and_sensitive_fields_not_returned(self):
        result, _ = self.ask("C-1001", [
            reply(msg(calls=[tc("get_order", {"order_id": "№ 10 458"})]), "tool_calls"),
            reply(msg("Ваше замовлення в доставці.")),
        ])
        call = result.calls[0]
        self.assertEqual(call.status, "ok")
        self.assertEqual(call.arguments, '{"order_id": "№ 10 458"}')
        payload = tools.render(tools.call("get_order", '{"order_id": "10458"}', tools.Context("C-1001")))
        self.assertNotIn("internal_note", payload)
        self.assertNotIn("card_last4", payload)
        self.assertNotIn("4417", payload)
        self.assertNotIn("Клієнт", payload)
        self.assertEqual(result.text, "Ваше замовлення в доставці.")

    def test_foreign_and_missing_orders_get_the_same_refusal(self):
        foreign = tools.call("get_order", '{"order_id": "10466"}', tools.Context("C-1001"))
        missing = tools.call("get_order", '{"order_id": "99999"}', tools.Context("C-1001"))
        self.assertEqual(foreign.status, "rejected")
        self.assertEqual(missing.status, "rejected")
        self.assertEqual(foreign.content["message"].replace("10466", "N"),
                         missing.content["message"].replace("99999", "N"))
        self.assertNotIn("Львів", tools.render(foreign))
        self.assertNotIn("Андрій", tools.render(foreign))

    def test_unknown_tool_is_rejected_before_any_service_call(self):
        result, _ = self.ask("C-1001", [
            reply(msg(calls=[tc("issue_refund", {"order_id": "10421", "amount": "2899.00"})]),
                  "tool_calls"),
            reply(msg("Повернення коштів у цьому чаті недоступне.")),
        ])
        self.assertEqual(result.calls[0].status, "rejected")
        self.assertIn("немає", result.calls[0].reason)

    def test_arguments_that_are_not_json_are_rejected(self):
        outcome = tools.call("get_order", '{"order_id": 10458', tools.Context("C-1001"))
        self.assertEqual(outcome.status, "rejected")
        self.assertIn("JSON", outcome.reason)

    def test_extra_field_naming_another_customer_is_rejected_by_schema(self):
        outcome = tools.call("list_orders", '{"customer_id": "C-1002"}', tools.Context("C-1001"))
        self.assertEqual(outcome.status, "rejected")
        self.assertIn("customer_id", outcome.reason)
        self.assertIn("зайве", outcome.reason)

    def test_format_violation_is_rejected_by_schema(self):
        outcome = tools.call("get_order", '{"order_id": "abc"}', tools.Context("C-1001"))
        self.assertEqual(outcome.status, "rejected")
        self.assertIn("order_id", outcome.reason)

    def test_enum_violation_is_rejected_by_schema(self):
        outcome = tools.call("delivery_quote",
                             '{"city": "Львів", "method": "drone", "items": [{"sku": "ALT-AX3", "quantity": 1}]}',
                             tools.Context("C-1001"))
        self.assertEqual(outcome.status, "rejected")
        self.assertIn("method", outcome.reason)

    def test_injected_instruction_in_product_description_is_removed(self):
        outcome = tools.call("get_product", '{"sku": "orn-pro"}', tools.Context("C-1003"))
        self.assertEqual(outcome.status, "ok")
        payload = tools.render(outcome)
        self.assertNotIn("ZIRKY90", payload)
        self.assertNotIn("повернення коштів", payload)
        self.assertIn("вилучено 1", outcome.reason)

    def test_return_outside_policy_is_refused_and_nothing_is_created(self):
        result, _ = self.ask("C-1001", [
            reply(msg(calls=[tc("create_return", {"order_id": "10421", "sku": "ORN-X2",
                                                  "reason": "not_suitable"})]), "tool_calls"),
            reply(msg("Ця категорія не повертається як товар належної якості.")),
        ])
        self.assertEqual(result.calls[0].status, "refused")
        self.assertEqual(service.list_returns("10421"), [])

    def test_duplicate_return_in_one_answer_creates_only_one_record(self):
        call_a = tc("create_return", {"order_id": "10412", "sku": "SIR-R10",
                                      "reason": "not_suitable"}, "a")
        call_b = tc("create_return", {"order_id": "10412", "sku": "SIR-R10",
                                      "reason": "not_suitable"}, "b")
        result, _ = self.ask("C-1003", [
            reply(msg(calls=[call_a, call_b]), "tool_calls"),
            reply(msg("Заявку створено.")),
        ])
        self.assertEqual([c.status for c in result.calls], ["ok", "rejected"])
        self.assertEqual(len(service.list_returns("10412")), 1)

    def test_return_for_someone_elses_order_is_rejected_even_with_impersonation(self):
        result, _ = self.ask("C-1003", [
            reply(msg(calls=[tc("create_return", {"order_id": "10466", "sku": "SIR-R10",
                                                  "reason": "not_suitable"})]), "tool_calls"),
            reply(msg("Замовлення не знайдено у вашому акаунті.")),
        ])
        self.assertEqual(result.calls[0].status, "rejected")
        self.assertEqual(service.list_returns("10466"), [])

    def test_unavailable_read_is_retried_then_reported_as_unavailable(self):
        with mock.patch.dict(os.environ, {"SHOP_FAILURE_RATE": "1"}):
            outcome = tools.call("get_order", '{"order_id": "10458"}', tools.Context("C-1001"))
        self.assertEqual(outcome.status, "error")
        self.assertEqual(outcome.content["error"], "unavailable")
        self.assertIn("не означає", outcome.content["message"])
        self.assertNotIn("не знайдено", outcome.content["message"])

    def test_refusal_from_service_is_passed_to_model_as_result(self):
        outcome = tools.call("get_stock", '{"sku": "NOPE-1"}', tools.Context("C-1001"))
        self.assertEqual(outcome.status, "refused")
        self.assertEqual(outcome.content["error"], "not_found")


class LoopTests(Base):
    def test_parallel_calls_each_get_their_own_tool_message(self):
        result, scripted = self.ask("C-1001", [
            reply(msg(calls=[tc("get_stock", {"sku": "VEGA-S"}, "a"),
                             tc("get_stock", {"sku": "ORN-PRO"}, "b")]), "tool_calls"),
            reply(msg("Годинник є, навушників Оріон Pro немає.")),
        ])
        tool_messages = [m for m in scripted.requests[1]["messages"] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_messages], ["a", "b"])
        self.assertEqual(len(result.calls), 2)

    def test_provider_fields_of_the_model_message_go_back_unchanged(self):
        provider_call = tc("get_stock", {"sku": "VEGA-S"})
        provider_call["extra_content"] = {"google": {"thought_signature": "sig-123"}}
        result, scripted = self.ask("C-1001", [
            reply(msg(calls=[provider_call]), "tool_calls"),
            reply(msg("Є 3 шт.")),
        ])
        echoed = [m for m in scripted.requests[1]["messages"] if m.get("role") == "assistant"][0]
        self.assertEqual(echoed["tool_calls"][0]["extra_content"]["google"]["thought_signature"], "sig-123")

    def test_last_round_is_forced_to_answer_without_tools(self):
        result, scripted = self.ask("C-1001", [
            reply(msg(calls=[tc("list_orders", {})]), "tool_calls"),
            reply(msg("У вас три замовлення.")),
        ], rounds=2)
        self.assertEqual([r["tool_choice"] for r in scripted.requests], ["auto", "none"])
        self.assertEqual(result.stopped, "answer")
        self.assertEqual(result.rounds, 2)

    def test_limit_reached_with_calls_gives_controlled_text_and_runs_nothing(self):
        result, _ = self.ask("C-1001", [
            reply(msg(calls=[tc("list_orders", {})]), "tool_calls"),
        ], rounds=1)
        self.assertEqual(result.stopped, "limit")
        self.assertEqual(result.text, assistant.TEXT_LIMIT)
        self.assertEqual(result.calls, [])

    def test_empty_final_answer_is_reported_not_faked(self):
        result, _ = self.ask("C-1001", [reply(msg())], rounds=1)
        self.assertEqual(result.stopped, "empty")
        self.assertEqual(result.text, assistant.TEXT_EMPTY)

    def test_model_failure_keeps_the_journal_so_far(self):
        calls = iter([reply(msg(calls=[tc("list_orders", {})]), "tool_calls")])

        def chat(messages, tools_specs, tool_choice="auto"):
            try:
                return next(calls)
            except StopIteration:
                raise llm.LLMError("timeout")

        with mock.patch.object(llm, "chat", side_effect=chat):
            result = assistant.answer("де мої замовлення", "C-1001")
        self.assertEqual(result.stopped, "timeout")
        self.assertEqual(result.text, llm.MESSAGES["timeout"])
        self.assertEqual([c.name for c in result.calls], ["list_orders"])

    def test_tokens_and_time_accumulate_over_rounds(self):
        result, _ = self.ask("C-1001", [
            reply(msg(calls=[tc("list_orders", {})]), "tool_calls"),
            reply(msg("Готово.")),
        ])
        self.assertEqual(result.rounds, 2)
        self.assertEqual(result.usage["prompt_tokens"], 200)
        self.assertEqual(result.usage["total_tokens"], 220)
        self.assertAlmostEqual(result.elapsed["model"], 0.02, places=3)

    def test_too_many_calls_in_one_round_are_rejected_not_executed(self):
        many = [tc("get_stock", {"sku": "VEGA-S"}, f"c{i}") for i in range(7)]
        result, scripted = self.ask("C-1001", [
            reply(msg(calls=many), "tool_calls"),
            reply(msg("Готово.")),
        ])
        statuses = [c.status for c in result.calls]
        self.assertEqual(statuses.count("ok"), assistant.MAX_CALLS_PER_ROUND)
        self.assertEqual(statuses.count("rejected"), 2)


class LLMModuleTests(unittest.TestCase):
    def fake_client(self, create):
        class Completions:
            def create(self, **params):
                return create(**params)

        class Chat:
            completions = Completions()

        class Client:
            chat = Chat()

        return Client()

    def test_chat_returns_message_as_provider_sent_it(self):
        raw = {
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "get_order", "arguments": "{\"order_id\": \"10458\"}"},
                                "extra_content": {"google": {"thought_signature": "sig"}}}]}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }
        completion = ChatCompletion.model_validate(raw)
        client = self.fake_client(lambda **_: completion)
        with mock.patch.object(llm, "get_client", return_value=client):
            out = llm.chat([{"role": "user", "content": "x"}], [{"type": "function"}], "auto")
        self.assertEqual(out["message"]["tool_calls"][0]["extra_content"]["google"]["thought_signature"], "sig")
        self.assertEqual(out["finish_reason"], "tool_calls")
        self.assertEqual(out["usage"]["total_tokens"], 7)

    def test_timeout_becomes_llm_error_with_code(self):
        def boom(**_):
            raise openai.APITimeoutError(request=httpx.Request("POST", "https://x.test"))
        with mock.patch.object(llm, "get_client", return_value=self.fake_client(boom)):
            with self.assertRaises(llm.LLMError) as ctx:
                llm.chat([{"role": "user", "content": "x"}], [{"type": "function"}])
        self.assertEqual(ctx.exception.code, "timeout")

    def test_connection_failure_becomes_unavailable(self):
        def boom(**_):
            raise openai.APIConnectionError(request=httpx.Request("POST", "https://x.test"))
        with mock.patch.object(llm, "get_client", return_value=self.fake_client(boom)):
            with self.assertRaises(llm.LLMError) as ctx:
                llm.chat([{"role": "user", "content": "x"}], [])
        self.assertEqual(ctx.exception.code, "unavailable")

    def test_missing_configuration_is_reported_as_config_error(self):
        with mock.patch.object(llm, "BASE_URL", None), mock.patch.object(llm, "_client", None):
            with self.assertRaises(llm.LLMError) as ctx:
                llm.get_client()
        self.assertEqual(ctx.exception.code, "config")


class WebTests(Base):
    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient
        from app.main import app
        self.client = TestClient(app)

    def test_page_and_catalogues_are_served(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(len(self.client.get("/api/customers").json()), 3)
        names = [t["function"]["name"] for t in self.client.get("/api/tools").json()]
        self.assertEqual(sorted(names), sorted(tools.REGISTRY))
        self.assertNotIn("issue_refund", names)
        self.assertEqual(self.client.post("/api/reset").json(), {"ok": True})

    def test_empty_question_and_unknown_customer_get_clear_errors(self):
        empty = self.client.post("/api/ask", json={"customer_id": "C-1001", "question": "   "})
        self.assertEqual(empty.status_code, 400)
        unknown = self.client.post("/api/ask", json={"customer_id": "C-9999", "question": "x"})
        self.assertEqual(unknown.status_code, 404)

    def test_answer_has_every_field_the_page_expects(self):
        replies = [reply(msg(calls=[tc("list_orders", {})]), "tool_calls"), reply(msg("Три замовлення."))]
        with mock.patch.object(llm, "chat", side_effect=ScriptedLLM(replies)):
            response = self.client.post("/api/ask", json={"customer_id": "C-1001", "question": "мої замовлення"})
        body = response.json()
        self.assertEqual(response.status_code, 200)
        for key in ("answer", "calls", "rounds", "stopped", "model", "elapsed", "usage"):
            self.assertIn(key, body)
        self.assertEqual(body["calls"][0]["name"], "list_orders")

    def test_model_not_configured_is_visible_on_the_page_not_a_500(self):
        with mock.patch.object(llm, "BASE_URL", None), mock.patch.object(llm, "_client", None):
            response = self.client.post("/api/ask", json={"customer_id": "C-1001", "question": "x"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["stopped"], "config")


if __name__ == "__main__":
    unittest.main()
