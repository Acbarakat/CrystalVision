-- Gilgamesh: Gilgamesh Morphing Time can only be used during your turn.
return { activated = { cp_cost = { "Lightning", "Lightning" }, special_discard = true,
    turn_only = true,
    on_resolve = function(ctx)
        local s = ctx:source(); s:gain_power(s:power()); s:grant_keyword("First Strike"); s:grant_keyword("Brave"); ctx:allow_attack_twice()
    end } }
