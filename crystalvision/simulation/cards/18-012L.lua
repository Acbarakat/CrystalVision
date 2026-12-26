-- Faris (18-012L): When Faris enters the field or attacks, deal 1000 damage to
-- all Forwards.
-- When Faris or a [Job (Warrior of Light)] Forward you control is dealt
-- damage, choose up to 1 Forward opponent controls. Deal it 3000 damage.
-- Damage 3 -- When Faris enters the field, you may search for 1 [Job (Warrior
-- of Light)] other than [Card Name (Faris)] and add it to your hand.
-- BLOCKED (not scripted): "When Faris or a [Job (Warrior of Light)] Forward
-- you control is dealt damage, ..." (needs a ForwardDamaged event)
local function sweep(ctx)
    for _, forward in ipairs(ctx:all_matching({ kind = "Forward" })) do
        forward:deal_damage(1000)
    end
end
return {
    on_enter = function(ctx)
        sweep(ctx)
        if ctx:controller_damage() >= 3 and ctx:may() then
            local card = ctx:search({ job = "Warrior of Light", exclude_name = "Faris" })
            if card then ctx:add_to_hand(card) end
        end
    end,
    on_attack = sweep,
}
