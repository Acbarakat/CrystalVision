-- White Tiger l'Cie Qun'mi (3-045R): First Strike
-- When 1 or more Forwards you control are chosen by your opponent's Summon,
-- its effect is cancelled if your opponent doesn't pay 《3》.
return {
    on_forwards_chosen_by_opponent = function(ctx)
        if not ctx:chooser_is_summon() then return end
        -- The opponent decides whether to pay (Game Research ruling).
        if not ctx:may_pay({ "any", "any", "any" }, "opponent") then
            ctx:cancel_chooser_effect()
        end
    end,
}
