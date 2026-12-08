return { on_enter = function(ctx) if ctx:may() then ctx:search_card_name("Odin") end end,
    activated = { cp_cost = { "Lightning" }, special_discard = true,
        on_resolve = function(ctx)
            local s = ctx:source(); s:grant_keyword("Haste"); s:grant_keyword("First Strike")
            local t = ctx:choose_opponent_forward(); if t then t:force_block(s) end
        end } }
