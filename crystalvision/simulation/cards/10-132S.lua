-- Terra (10-132S): EX BURST When Terra enters the field, choose 1 Summon in
-- your Break Zone. Add it to your hand.
-- When you cast a Summon, choose 1 Forward opponent controls. Deal it 2000
-- damage.
local function recover(ctx) ctx:return_card_from_break_zone({ type = "Summon" }) end
return {
    on_enter = recover,
    on_ex_burst = recover,
    summon_cast_scope = "mine",
    on_summon_cast = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:deal_damage(2000) end
    end,
}
