import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from "npm:@supabase/supabase-js@2";

// Gemini 인증 헤더: 공식 문서대로 키 형식(AIza... / AQ.... auth key)과 상관없이 x-goog-api-key 헤더로 보낸다
function geminiAuth(key: string): Record<string, string> {
  return { "x-goog-api-key": key };
}

// data 테이블에서 embedding이 비어 있는 행을 Gemini로 임베딩해서 저장한다.
const MODEL = "gemini-embedding-2";
const DIMS = 768;

const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
};

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { ...cors, "Content-Type": "application/json" },
  });
}

Deno.serve(async (req) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: cors });

  const url = Deno.env.get("SUPABASE_URL")!;
  const serviceKey = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!;
  const geminiKey = Deno.env.get("GEMINI_API_KEY")?.trim();
  if (!geminiKey) return json({ error: "GEMINI_API_KEY secret is not set" }, 500);

  const admin = createClient(url, serviceKey);

  // 로그인한 사용자만 실행 가능
  const token = (req.headers.get("Authorization") ?? "").replace(/^Bearer\s+/i, "");
  const { data: userData, error: userErr } = await admin.auth.getUser(token);
  if (userErr || !userData?.user) return json({ error: "login required" }, 401);

  const { data: rows, error } = await admin
    .from("data")
    .select("id, text, category:category_id(title)")
    .is("embedding", null)
    .not("text", "is", null)
    .order("id")
    .limit(100);
  if (error) return json({ error: error.message }, 500);
  if (!rows.length) return json({ embedded: 0 });

  // gemini-embedding-2는 task_type 대신 문서용 접두어를 텍스트에 붙인다
  const requests = rows.map((r: any) => ({
    model: `models/${MODEL}`,
    content: { parts: [{ text: `title: ${r.category?.title ?? "none"} | text: ${r.text}` }] },
    output_dimensionality: DIMS,
  }));

  const res = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:batchEmbedContents`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json", ...geminiAuth(geminiKey) },
      body: JSON.stringify({ requests }),
    },
  );
  if (!res.ok) return json({ error: `Gemini ${res.status}: ${await res.text()}` }, 502);
  const { embeddings } = await res.json();

  let embedded = 0;
  for (let i = 0; i < rows.length; i++) {
    const values: number[] | undefined = embeddings?.[i]?.values;
    if (!values || values.length !== DIMS) {
      return json({ error: `unexpected embedding size for id ${rows[i].id}: ${values?.length}` }, 502);
    }
    const { error: upErr } = await admin
      .from("data")
      .update({ embedding: JSON.stringify(values) })
      .eq("id", rows[i].id);
    if (upErr) return json({ error: upErr.message, embedded }, 500);
    embedded++;
  }
  return json({ embedded });
});
