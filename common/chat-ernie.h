#pragma once

// ERNIE 5.5 text protocol: baidu/ERNIE-5.5-Flash-Preview/encoding_ernie.py at cf778e9.
inline constexpr char ERNIE55_CHAT_TEMPLATE[] = R"jinja(
{%- macro text(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable -%}
        {%- for part in content -%}
            {%- if part.type == 'text' -%}
                {{- part.text -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}
{%- set thinking_off = enable_thinking is defined and (enable_thinking == false or enable_thinking == 'false') -%}
{%- if options is defined and options.thinking_mode is defined and options.thinking_mode in ['close', 'false'] -%}
    {%- set thinking_off = true -%}
{%- endif -%}
{{- '<|ERNIE_MASK|><|ernie:im_start|>system\n' -}}
{%- if messages and messages[0].role == 'system' -%}
    {{- '<ernie:system_setting>\n' + text(messages[0].content) + '\n</ernie:system_setting>\n' -}}
{%- endif -%}
{{- '<ernie:global_setting>' -}}
{%- if not thinking_off -%}
    {{- '\nreasoning_effort=' + (reasoning_effort if reasoning_effort is defined else 'high') -}}
{%- endif -%}
{%- if tools and not (options is defined and options.parallel_tool_calls is defined and options.parallel_tool_calls in [false, 'false']) -%}
    {{- '\nparallel_tool_calls=True' -}}
{%- endif -%}
{{- '\n</ernie:global_setting>' -}}
{%- if tools -%}
    {{- '\n<ernie:tool_list>\n[' -}}
    {%- for tool in tools -%}
        {{- tool | tojson -}}
        {{- ', ' if not loop.last else '' -}}
    {%- endfor -%}
    {{- ']\n</ernie:tool_list>' -}}
{%- endif -%}
{{- '<|ernie:im_end|>\n' -}}
{%- for message in messages -%}
    {%- if message.role == 'user' or (message.role == 'system' and not loop.first) -%}
        {{- '<|ernie:im_start|>' + message.role + '\n' + text(message.content) + '<|ernie:im_end|>' -}}
        {{- '\n' if not loop.last else '' -}}
    {%- elif message.role == 'assistant' -%}
        {{- '<|ernie:im_start|>assistant\n<ernie:think>' -}}
        {%- if not thinking_off and message.reasoning_content is defined -%}
            {{- message.reasoning_content -}}
        {%- endif -%}
        {{- '</ernie:think>' + text(message.content) -}}
        {%- if message.tool_calls -%}
            {{- '<ernie:tool_call>\n' -}}
            {%- for call in message.tool_calls -%}
                {{- '<invoke name="' + call.function.name + '">' -}}
                {%- for name, value in call.function.arguments | dictsort(case_sensitive=true) -%}
                    {{- '<parameter name="' + name + '">' -}}
                    {{- value if value is string else value | tojson -}}
                    {{- '</parameter>' -}}
                {%- endfor -%}
                {{- '</invoke>\n' -}}
            {%- endfor -%}
            {{- '</ernie:tool_call>' -}}
        {%- endif -%}
        {{- '<|ernie:im_end|>' -}}
        {{- '\n' if not loop.last else '' -}}
    {%- elif message.role == 'tool' -%}
        {%- if loop.first or messages[loop.index0 - 1].role != 'tool' -%}
            {{- '<|ernie:im_start|>tool' -}}
        {%- endif -%}
        {{- '\n<ernie:tool_output>' + text(message.content) + '</ernie:tool_output>' -}}
        {%- if loop.last or messages[loop.index0 + 1].role != 'tool' -%}
            {{- '<|ernie:im_end|>' -}}
            {{- '\n' if not loop.last else '' -}}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '\n<|ernie:im_start|>assistant\n<ernie:think>' -}}
    {{- '</ernie:think>' if thinking_off else '' -}}
{%- endif -%}
)jinja";
