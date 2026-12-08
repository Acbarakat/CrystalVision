return { activated = { cp_cost = { "Lightning", "Lightning" }, special_discard = true,
    on_resolve = function(ctx)
        local s = ctx:source(); s:gain_power(s:power()); s:grant_keyword("First Strike"); s:grant_keyword("Brave"); ctx:allow_attack_twice()
    end } }
