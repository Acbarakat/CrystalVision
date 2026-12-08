return { activated = { cp_cost = { "Earth", "any" }, dull_source = false,
    special_discard = true, on_resolve = function(ctx)
        local s = ctx:source(); s:gain_power(5000); s:grant_keyword("First Strike"); s:grant_keyword("Brave")
    end } }
