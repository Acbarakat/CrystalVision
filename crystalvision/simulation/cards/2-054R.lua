-- Edge: Edge cannot be blocked by a Forward of cost 4 or more (printed block
-- restriction, read from the card text by the rules engine). When Edge deals
-- damage to your opponent, activate all the Backups you control.
return {
    on_damage_opponent = function(ctx)
        ctx:activate_backups()
    end,
}
