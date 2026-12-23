-- Kelger (3-108H): Haste
-- When Kelger enters the field, you may play 1 [Job (Dawn Warrior)] from
-- your hand onto the field.
-- Lupine Attack 《S》: Kelger gains +6000 power until the end of the turn.
return {
    on_enter = function(ctx)
        ctx:play_from_hand_spec({ job = "Dawn Warrior", optional = true })
    end,
    activated = {
        special_discard = true,
        on_resolve = function(ctx)
            ctx:source():gain_power(6000)
        end,
    },
}
