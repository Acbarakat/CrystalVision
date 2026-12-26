-- Man in Black (17-096H): You cannot play Man in Black or [Card Name (Golbez)]
-- while already in control of either Character.
-- When Man in Black enters the field or attacks, choose 1 Summon in your Break
-- Zone. Remove it from the game. You can cast it at any time you could
-- normally cast it.
-- When you cast a Summon, choose up to 1 Forward. It gains "This Forward
-- cannot attack or block." until the end of the turn.
-- BLOCKED (not scripted): "You cannot play Man in Black or [Card Name (Golbez)]
-- while already in control of either Character." (needs a play restriction);
-- "When Man in Black enters the field or attacks, ... You can cast it at any
-- time you could normally cast it." (needs casting from the removed zone)
return {
    summon_cast_scope = "mine",
    on_summon_cast = function(ctx)
        for _, target in ipairs(ctx:choose_targets({ kind = "Forward", up_to = true })) do
            target:grant_keyword("Cannot Attack")
            target:grant_keyword("Cannot Block")
        end
    end,
}
