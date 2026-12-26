-- Yuna (12-105L): When Yuna enters the field, if a Forward you controlled
-- formed a party this turn, draw 2 cards.
-- When Yuna forms a party and attacks, choose 1 Forward. It loses 4000 power
-- for each attacking Forward until the end of the turn.
-- 《0》: Name 1 Element other than Light or Dark. Yuna becomes the named Element
-- until the end of the turn. You can only use this ability once per turn.
-- BLOCKED (not scripted): "When Yuna enters the field, if a Forward you
-- controlled formed a party this turn, draw 2 cards." (needs a record of this
-- turn's party attacks)
return {
    on_attack = function(ctx)
        if not ctx:is_party_attack() then return end
        local target = ctx:choose_target({ kind = "Forward" })
        if target then target:gain_power(-4000 * #ctx:party_members()) end
    end,
    activated = {
        once_per_turn = true,
        on_resolve = function(ctx)
            local element = ctx:choose_element(true)
            ctx:source():set_named_element(element)
        end,
    },
}
