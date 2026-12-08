-- Auron: When Auron deals damage to your opponent, you may play 1 Fire Backup
-- from your hand onto the field dull.
return {
    on_damage_opponent = function(ctx)
        if not ctx:can_play_from_hand("Backup", "Fire") then return end
        if ctx:may() then ctx:play_from_hand("Backup", "Fire", nil, true) end
    end,
}
