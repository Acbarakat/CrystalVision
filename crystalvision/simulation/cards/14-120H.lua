-- Tifa (14-120H): When Tifa enters the field, you may search for 1 [Card Name
-- (Cloud)] and add it to your hand.
-- When a Forward other than Tifa you control attacks, it gains +1000 power
-- until the end of the turn.
-- Damage 6 -- When Tifa enters the field, you may play 1 [Category (VII)]
-- Character from your hand onto the field.
return {
    on_enter = function(ctx)
        if ctx:may() then ctx:search_card_name("Cloud") end
        if ctx:controller_damage() >= 6 then
            ctx:play_from_hand_spec({ kind = "Character", category = "VII", optional = true })
        end
    end,
    global_attack = true,
    on_attack = function(ctx)
        local attacker = ctx:attacked_forward()
        if attacker and not attacker:is_source() then attacker:gain_power(1000) end
    end,
}
